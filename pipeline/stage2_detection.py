"""
Decoupled Stage 2 — Lesion Detection & Candidate Proposal (`pipeline/stage2_detection.py`, v3.0).

Separates *finding where candidate abnormalities exist* from *tracing their exact 3D boundaries*:
  1. Zero-VRAM Deterministic 3D HU & Multi-Phase Anomaly Detectors:
       - Calcifications / calculi (`>= 130 HU` inside eroded pancreas, kidneys, gallbladder, liver)
       - Fluid / simple cyst hypodense clusters (`-10..22 HU`, `hu_delta <= -15 HU`, `>= 6 mm`)
       - Multi-phase focal enhancement / washout cluster detector (`abs(hu_delta) >= 15 HU`)
       - Pulmonary consolidation / nodule screen (`> -300 HU` inside lung masks when chest in FOV)
       - Extravesical peritoneal fluid screen (explicitly masking out `urinary_bladder`)
  2. 3D Foundation VLM Abnormality Proposals (Merlin / Pillar0-HeadCT)
  3. Primary Segmentation Sweep Proposals (strictly as candidate proposals, NEVER final diagnoses)

Emits deduplicated 3D candidate bounding boxes + seed centroids into `stage2_detections.json`.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pipeline.hu_biomarkers import (
    DEFAULT_ORGAN_ID_TO_NAME,
    detect_extravesical_peritoneal_fluid,
    detect_focal_hypodense_hepatic_masses,
    detect_intra_organ_calcifications,
    detect_intra_organ_cysts,
)
from pipeline.lesion_analysis import compute_subregion_from_bbox, label_connected_components_3d


@dataclass(frozen=True)
class CandidateProposal:
    """Single Stage 2 candidate abnormality proposal passed to Stage 3 refinement."""

    candidate_id: str
    source: str  # "deterministic_hu", "multiphase_delta", "segmentation_sweep", "merlin_3d", "pillar0_head"
    prompt_or_type: str
    target_organ: str
    seed_centroid_xyz: Optional[Tuple[float, float, float]]
    bbox_xyz: Optional[Tuple[int, int, int, int, int, int]]
    estimated_diameter_mm: Optional[float]
    estimated_mean_hu: Optional[float]
    confidence_pct: Optional[float]
    subregion: Optional[str] = None
    notes: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _voxel_volume_cc(spacing_mm: Tuple[float, float, float]) -> float:
    return (float(spacing_mm[0]) * float(spacing_mm[1]) * float(spacing_mm[2])) / 1000.0


def _bbox_and_centroid(
    coords: Sequence[Tuple[int, int, int]],
    spacing_mm: Tuple[float, float, float],
) -> Tuple[Tuple[int, int, int, int, int, int], Tuple[float, float, float], float]:
    xs = [c[0] for c in coords]
    ys = [c[1] for c in coords]
    zs = [c[2] for c in coords]
    bbox = (min(xs), max(xs), min(ys), max(ys), min(zs), max(zs))
    cx = sum(xs) / float(len(coords))
    cy = sum(ys) / float(len(coords))
    cz = sum(zs) / float(len(coords))
    dx_mm = (bbox[1] - bbox[0] + 1) * float(spacing_mm[0])
    dy_mm = (bbox[3] - bbox[2] + 1) * float(spacing_mm[1])
    dz_mm = (bbox[5] - bbox[4] + 1) * float(spacing_mm[2])
    diag_mm = math.sqrt(dx_mm ** 2 + dy_mm ** 2 + dz_mm ** 2)
    return bbox, (round(cx, 2), round(cy, 2), round(cz, 2)), round(diag_mm, 2)


def _get_val(vol: Any, x: int, y: int, z: int) -> float:
    return float(vol[x][y][z])


def _get_shape(vol: Any) -> Tuple[int, int, int]:
    if hasattr(vol, "shape"):
        return (int(vol.shape[0]), int(vol.shape[1]), int(vol.shape[2]))
    nx = len(vol)
    ny = len(vol[0]) if nx else 0
    nz = len(vol[0][0]) if ny else 0
    return (nx, ny, nz)


def _resolve_candidate_subregion(
    org_name: str,
    centroid: Optional[Tuple[float, float, float]],
    organs_map: Dict[str, Any],
) -> Optional[str]:
    if centroid is None:
        return None
    oinfo = organs_map.get(org_name) if isinstance(organs_map, dict) else None
    bbox = (oinfo or {}).get("bbox") if isinstance(oinfo, dict) else None
    if bbox is not None and len(bbox) == 6:
        return compute_subregion_from_bbox(org_name, centroid, tuple(int(v) for v in bbox))
    return org_name.replace("_", " ") if org_name else None


def _detect_multiphase_enhancement_candidates(
    phase_hu_volumes: Dict[str, Any],
    organ_label_map: Any,
    spacing_mm: Tuple[float, float, float],
    organs_map: Optional[Dict[str, Any]] = None,
    min_delta_hu: float = 15.0,
    min_volume_cc: float = 0.25,
) -> List[CandidateProposal]:
    """Detect focal intra-organ clusters showing >= 15 HU change between contrast phases."""
    if not phase_hu_volumes or len(phase_hu_volumes) < 2 or "non_contrast" not in phase_hu_volumes:
        return []
    other_phase = None
    for k in ("arterial", "portal_venous", "delayed"):
        if k in phase_hu_volumes:
            other_phase = k
            break
    if other_phase is None:
        return []

    base_vol = phase_hu_volumes["non_contrast"]
    enh_vol = phase_hu_volumes[other_phase]
    nx, ny, nz = _get_shape(base_vol)
    voxel_cc = _voxel_volume_cc(spacing_mm)

    name_to_ids = {v: k for k, v in DEFAULT_ORGAN_ID_TO_NAME.items()}
    target_organs = ("liver", "kidney_right", "kidney_left", "pancreas")
    proposals: List[CandidateProposal] = []

    for org_name in target_organs:
        oid = name_to_ids.get(org_name)
        if oid is None:
            continue
        delta_mask = [[[False for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]
        any_hit = False
        for x in range(nx):
            for y in range(ny):
                for z in range(nz):
                    if int(_get_val(organ_label_map, x, y, z)) == oid:
                        diff = _get_val(enh_vol, x, y, z) - _get_val(base_vol, x, y, z)
                        if abs(diff) >= min_delta_hu:
                            delta_mask[x][y][z] = True
                            any_hit = True
        if not any_hit:
            continue
        comps = label_connected_components_3d(delta_mask)
        for idx, coords in enumerate(comps, start=1):
            vol_cc = len(coords) * voxel_cc
            if vol_cc < min_volume_cc:
                continue
            bbox, centroid, diag_mm = _bbox_and_centroid(coords, spacing_mm)
            mean_enh = sum(_get_val(enh_vol, x, y, z) for x, y, z in coords) / len(coords)
            mean_nc = sum(_get_val(base_vol, x, y, z) for x, y, z in coords) / len(coords)
            proposals.append(
                CandidateProposal(
                    candidate_id=f"multiphase_{org_name}_{idx}",
                    source="multiphase_delta",
                    prompt_or_type=f"{org_name.split('_')[0]} tumor",
                    target_organ=org_name,
                    seed_centroid_xyz=centroid,
                    bbox_xyz=bbox,
                    estimated_diameter_mm=diag_mm,
                    estimated_mean_hu=round(mean_enh, 2),
                    confidence_pct=78.0,
                    subregion=_resolve_candidate_subregion(org_name, centroid, organs_map or {}),
                    notes=f"Multi-phase delta ({other_phase} - non_contrast = {mean_enh - mean_nc:+.1f} HU).",
                )
            )
    return proposals


def _detect_lung_opacity_candidates(
    volume_hu: Any,
    organ_label_map: Any,
    spacing_mm: Tuple[float, float, float],
    organs_map: Optional[Dict[str, Any]] = None,
    min_volume_cc: float = 0.25,
) -> List[CandidateProposal]:
    """Detect focal > -300 HU nodule/consolidation clusters inside segmented lung masks."""
    nx, ny, nz = _get_shape(volume_hu)
    voxel_cc = _voxel_volume_cc(spacing_mm)
    name_to_ids = {v: k for k, v in DEFAULT_ORGAN_ID_TO_NAME.items()}
    proposals: List[CandidateProposal] = []

    for lung_name in ("lung_right", "lung_left"):
        oid = name_to_ids.get(lung_name)
        if oid is None:
            continue
        op_mask = [[[False for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]
        any_hit = False
        for x in range(nx):
            for y in range(ny):
                for z in range(nz):
                    if int(_get_val(organ_label_map, x, y, z)) == oid:
                        hu = _get_val(volume_hu, x, y, z)
                        if -300.0 <= hu <= 150.0:
                            op_mask[x][y][z] = True
                            any_hit = True
        if not any_hit:
            continue
        comps = label_connected_components_3d(op_mask)
        for idx, coords in enumerate(comps, start=1):
            vol_cc = len(coords) * voxel_cc
            if vol_cc < min_volume_cc:
                continue
            bbox, centroid, diag_mm = _bbox_and_centroid(coords, spacing_mm)
            mean_hu = sum(_get_val(volume_hu, x, y, z) for x, y, z in coords) / len(coords)
            prompt = "lung consolidation" if diag_mm >= 30.0 else "lung nodule"
            proposals.append(
                CandidateProposal(
                    candidate_id=f"lung_opacity_{lung_name}_{idx}",
                    source="deterministic_hu",
                    prompt_or_type=prompt,
                    target_organ=lung_name,
                    seed_centroid_xyz=centroid,
                    bbox_xyz=bbox,
                    estimated_diameter_mm=diag_mm,
                    estimated_mean_hu=round(mean_hu, 2),
                    confidence_pct=70.0,
                    subregion=_resolve_candidate_subregion(lung_name, centroid, organs_map or {}),
                    notes=f"Pulmonary soft-tissue density cluster (> -300 HU) inside {lung_name}.",
                )
            )
    return proposals


def _deduplicate_candidates(
    candidates: Sequence[CandidateProposal],
    spacing_mm: Tuple[float, float, float],
    merge_distance_mm: float = 15.0,
) -> List[CandidateProposal]:
    """Deduplicate spatially overlapping proposals targeting the same organ."""
    kept: List[CandidateProposal] = []
    for cand in candidates:
        merged = False
        if cand.seed_centroid_xyz is not None:
            for existing in kept:
                if existing.target_organ != cand.target_organ:
                    continue
                if existing.seed_centroid_xyz is None:
                    continue
                dx = (existing.seed_centroid_xyz[0] - cand.seed_centroid_xyz[0]) * float(spacing_mm[0])
                dy = (existing.seed_centroid_xyz[1] - cand.seed_centroid_xyz[1]) * float(spacing_mm[1])
                dz = (existing.seed_centroid_xyz[2] - cand.seed_centroid_xyz[2]) * float(spacing_mm[2])
                if math.sqrt(dx * dx + dy * dy + dz * dz) <= merge_distance_mm and (
                    existing.prompt_or_type.lower() == cand.prompt_or_type.lower()
                    or existing.source == cand.source
                ):
                    merged = True
                    break
        if not merged:
            kept.append(cand)
    return kept


def run_stage2_detection(
    volume_hu: Any,
    organ_label_map: Optional[Any],
    spacing_mm: Tuple[float, float, float],
    organ_panel: Optional[Dict[str, Any]] = None,
    phase_hu_volumes: Optional[Dict[str, Any]] = None,
    vlm_proposals: Optional[Sequence[Dict[str, Any]]] = None,
    segmentation_candidates: Optional[Sequence[Tuple[str, Any, Any]]] = None,
    region: str = "abdomen",
    output_json_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """
    Execute Stage 2 candidate anomaly detection without performing final boundary segmentation.
    Writes `stage2_detections.json` contract (`candidates` + `proposal_sources`).
    """
    proposals: List[CandidateProposal] = []
    sources_used = set()

    # 1. Zero-VRAM Deterministic HU Detectors (calcifications, cysts, extravesical fluid, lung)
    organs_map = (organ_panel or {}).get("organs", {}) if isinstance(organ_panel, dict) else {}

    def _locate_seed_centroid(org_name: str, mode: str) -> Optional[Tuple[float, float, float]]:
        oid = {v: k for k, v in DEFAULT_ORGAN_ID_TO_NAME.items()}.get(org_name)
        if oid is None or organ_label_map is None:
            return None
        search_vol = (
            phase_hu_volumes.get("non_contrast")
            if (mode == "calc" and isinstance(phase_hu_volumes, dict) and phase_hu_volumes.get("non_contrast") is not None)
            else volume_hu
        )
        nx, ny, nz = _get_shape(search_vol)
        pts: List[Tuple[int, int, int]] = []
        for x in range(nx):
            for y in range(ny):
                for z in range(nz):
                    if int(_get_val(organ_label_map, x, y, z)) != oid:
                        continue
                    hu = _get_val(search_vol, x, y, z)
                    if mode == "calc" and hu >= 130.0:
                        pts.append((x, y, z))
                    elif mode == "cyst" and -10.0 <= hu <= 22.0:
                        pts.append((x, y, z))
        if not pts:
            return None
        return (
            round(sum(p[0] for p in pts) / len(pts), 2),
            round(sum(p[1] for p in pts) / len(pts), 2),
            round(sum(p[2] for p in pts) / len(pts), 2),
        )

    if organ_label_map is not None and organs_map:
        sources_used.add("deterministic_hu")
        calc_flags = (
            list(organ_panel.get("calcification_findings") or [])
            if isinstance(organ_panel, dict) and organ_panel.get("calcification_findings") is not None
            else detect_intra_organ_calcifications(
                volume_hu, organ_label_map, spacing_mm, organs_map, phase_hu_volumes=phase_hu_volumes
            )
        )
        for idx, cflag in enumerate(calc_flags, start=1):
            org = str(cflag.get("organ") or "unspecified")
            cent = tuple(cflag["centroid_voxel"]) if cflag.get("centroid_voxel") else _locate_seed_centroid(org, "calc")
            subreg = cflag.get("subregion") or _resolve_candidate_subregion(org, cent, organs_map)
            proposals.append(
                CandidateProposal(
                    candidate_id=f"det_calc_{idx}",
                    source="deterministic_hu",
                    prompt_or_type=str(cflag.get("finding_name") or "calcification"),
                    target_organ=org,
                    seed_centroid_xyz=cent,
                    bbox_xyz=None,
                    estimated_diameter_mm=cflag.get("max_3d_diameter_mm"),
                    estimated_mean_hu=cflag.get("peak_hu") or cflag.get("mean_hu"),
                    confidence_pct=88.0,
                    subregion=subreg,
                    notes=str(cflag.get("detail") or ""),
                )
            )

        cyst_flags = (
            list(organ_panel.get("cyst_findings") or [])
            if isinstance(organ_panel, dict) and organ_panel.get("cyst_findings") is not None
            else detect_intra_organ_cysts(volume_hu, organ_label_map, spacing_mm, organs_map)
        )
        for idx, cy in enumerate(cyst_flags, start=1):
            org = str(cy.get("organ") or "kidney")
            prompt_name = (
                "kidney cyst"
                if "kidney" in org
                else ("pancreatic cyst" if "pancreas" in org else "liver cyst")
            )
            cent = tuple(cy["centroid_voxel"]) if cy.get("centroid_voxel") else _locate_seed_centroid(org, "cyst")
            subreg = cy.get("subregion") or _resolve_candidate_subregion(org, cent, organs_map)
            proposals.append(
                CandidateProposal(
                    candidate_id=f"det_cyst_{idx}",
                    source="deterministic_hu",
                    prompt_or_type=prompt_name,
                    target_organ=org,
                    seed_centroid_xyz=cent,
                    bbox_xyz=None,
                    estimated_diameter_mm=cy.get("max_3d_diameter_mm"),
                    estimated_mean_hu=cy.get("mean_hu"),
                    confidence_pct=85.0,
                    subregion=subreg,
                    notes=str(cy.get("detail") or ""),
                )
            )

        hepatic_masses = (
            list(organ_panel.get("hepatic_mass_findings") or [])
            if isinstance(organ_panel, dict) and organ_panel.get("hepatic_mass_findings") is not None
            else detect_focal_hypodense_hepatic_masses(
                volume_hu,
                organ_label_map,
                spacing_mm,
                organs_map,
                detected_phase=(organ_panel or {}).get("detected_contrast_phase") if isinstance(organ_panel, dict) else None,
                phase_hu_volumes=phase_hu_volumes,
            )
        )
        for idx, hm in enumerate(hepatic_masses, start=1):
            cent = tuple(float(v) for v in hm["centroid_voxel"]) if hm.get("centroid_voxel") else None
            bbox_t = tuple(int(v) for v in hm["bbox_xyz"]) if hm.get("bbox_xyz") and len(hm["bbox_xyz"]) == 6 else None
            subreg = hm.get("subregion") or _resolve_candidate_subregion("liver", cent, organs_map)
            proposals.append(
                CandidateProposal(
                    candidate_id=f"det_hepatic_mass_{idx}",
                    source="deterministic_hu",
                    prompt_or_type="focal hepatic mass",
                    target_organ="liver",
                    seed_centroid_xyz=cent,
                    bbox_xyz=bbox_t,
                    estimated_diameter_mm=hm.get("max_3d_diameter_mm"),
                    estimated_mean_hu=hm.get("mean_hu"),
                    confidence_pct=86.0,
                    subregion=subreg,
                    notes=str(hm.get("detail") or ""),
                )
            )

        fluid = (
            dict(organ_panel.get("extravesical_fluid_screen") or {})
            if isinstance(organ_panel, dict) and isinstance(organ_panel.get("extravesical_fluid_screen"), dict)
            else detect_extravesical_peritoneal_fluid(volume_hu, organ_label_map, spacing_mm, organs_map)
        )
        if fluid.get("extravesical_fluid_present"):
            proposals.append(
                CandidateProposal(
                    candidate_id="det_fluid_1",
                    source="deterministic_hu",
                    prompt_or_type="ascites",
                    target_organ="peritoneal_cavity",
                    seed_centroid_xyz=None,
                    bbox_xyz=None,
                    estimated_diameter_mm=None,
                    estimated_mean_hu=fluid.get("mean_hu"),
                    confidence_pct=75.0,
                    notes=str(fluid.get("detail") or ""),
                )
            )

        if region in {"chest", "chest_abdomen", "whole_body"} or (
            organ_panel and organ_panel.get("chest_screen_flags")
        ):
            proposals.extend(_detect_lung_opacity_candidates(volume_hu, organ_label_map, spacing_mm, organs_map=organs_map))

    # 2. Multi-phase focal delta proposals
    if phase_hu_volumes and organ_label_map is not None:
        mp_props = _detect_multiphase_enhancement_candidates(
            phase_hu_volumes, organ_label_map, spacing_mm, organs_map=organs_map
        )
        if mp_props:
            sources_used.add("multiphase_delta")
            proposals.extend(mp_props)

    # 3. Primary 3D segmentation sweep masks strictly treated as candidate proposals
    for idx, (prompt_name, mask_xyz, meas) in enumerate(segmentation_candidates or [], start=1):
        detected = bool(getattr(meas, "detected", False) if not isinstance(meas, dict) else meas.get("detected", False))
        if not detected or mask_xyz is None:
            continue
        sources_used.add("segmentation_sweep")
        comps = label_connected_components_3d(mask_xyz)
        if not comps:
            continue
        for cidx, coords in enumerate(comps[:5], start=1):
            if len(coords) * _voxel_volume_cc(spacing_mm) < 0.15:
                continue
            bbox, centroid, diag_mm = _bbox_and_centroid(coords, spacing_mm)
            prob = getattr(meas, "mean_probability_pct", None) if not isinstance(meas, dict) else meas.get("mean_probability_pct")
            proposals.append(
                CandidateProposal(
                    candidate_id=f"seg_{idx}_{cidx}",
                    source="segmentation_sweep",
                    prompt_or_type=prompt_name,
                    target_organ=prompt_name.split()[0],
                    seed_centroid_xyz=centroid,
                    bbox_xyz=bbox,
                    estimated_diameter_mm=diag_mm,
                    estimated_mean_hu=None,
                    confidence_pct=float(prob) if prob is not None else 60.0,
                    notes=f"3D segmentation sweep proposal for '{prompt_name}'.",
                )
            )

    # 4. 3D VLM Abnormality Proposals (Merlin / Pillar0-HeadCT)
    for idx, vp in enumerate(vlm_proposals or [], start=1):
        if not isinstance(vp, dict):
            continue
        src = str(vp.get("source") or "vlm_3d")
        sources_used.add(src)
        proposals.append(
            CandidateProposal(
                candidate_id=f"vlm_{idx}",
                source=src,
                prompt_or_type=str(vp.get("finding_name") or vp.get("label") or "abnormality"),
                target_organ=str(vp.get("target_organ") or "unspecified"),
                seed_centroid_xyz=tuple(vp["seed_centroid_xyz"]) if vp.get("seed_centroid_xyz") else None,
                bbox_xyz=None,
                estimated_diameter_mm=vp.get("estimated_diameter_mm"),
                estimated_mean_hu=vp.get("estimated_mean_hu"),
                confidence_pct=vp.get("confidence_pct"),
                notes=str(vp.get("notes") or "3D VLM abnormality flag triggering verification."),
            )
        )

    deduped = _deduplicate_candidates(proposals, spacing_mm=spacing_mm)
    contract = {
        "schema_version": "3.0",
        "stage": "stage2_detections",
        "status": "COMPLETED",
        "region": region,
        "proposal_sources": sorted(sources_used),
        "candidate_count": len(deduped),
        "candidates": [c.to_dict() for c in deduped],
    }

    if output_json_path is not None:
        dest = Path(output_json_path).expanduser().resolve()
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(contract, indent=2), encoding="utf-8")

    return contract
