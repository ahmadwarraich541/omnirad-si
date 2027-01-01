"""
Deterministic HU Candidate Adapter (`pipeline/detectors/hu_candidate_adapter.py`, v4.0 Sprint 2).

Adapts zero-VRAM deterministic HU findings (`hepatic_mass_findings`, `cyst_findings`,
`calcification_findings`, `extravesical_peritoneal_fluid`, `chest_screen_flags`,
`bone_screen_flags`) plus focal soft-tissue mass screening inside segmented breast parenchyma
(`breast_left=19`, `breast_right=20`) into standardized `CandidateFinding` objects tagged with
v4.0 anatomical regions (`thorax_breast_axilla`, `abdomen`, `pelvis_bones`).
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from pipeline.detectors.base import (
    Base3DDetector,
    DetectorRunOutput,
    classify_anatomical_region,
    make_finding_id,
)
from pipeline.lesion_analysis import label_connected_components_3d
from pipeline.schemas import (
    CalibratedConfidence,
    CandidateFinding,
    NativeVolumeRef,
    UnableToAssessFlag,
    coarse_to_native_bbox,
    coarse_to_native_voxel,
)


def _screen_breast_focal_masses(
    volume_hu_coarse: Any,
    organ_label_map_coarse: Any,
    coarse_spacing_mm: Tuple[float, float, float],
    min_volume_cc: float = 0.25,
) -> List[Dict[str, Any]]:
    """
    Zero-VRAM focal soft-tissue mass screen (`>= 15 HU` inside adipose breast parenchyma
    IDs 19/20) to surface candidate breast masses for Sprint 3 regional VLM verification.
    """
    if volume_hu_coarse is None or organ_label_map_coarse is None:
        return []
    dx, dy, dz = [float(s) for s in coarse_spacing_mm[:3]]
    vox_cc = (dx * dy * dz) / 1000.0
    hits: List[Dict[str, Any]] = []

    try:
        import numpy as np

        vol = np.asarray(volume_hu_coarse, dtype=np.float32)
        org = np.asarray(organ_label_map_coarse, dtype=np.int32)
        for bid, bname in ((19, "left breast"), (20, "right breast")):
            bmask = org == bid
            if int(bmask.sum()) < 16:
                continue
            cand = bmask & (vol >= 15.0) & (vol <= 120.0)
            if not cand.any():
                continue
            for comp in label_connected_components_3d(cand):
                vol_cc = len(comp) * vox_cc
                if vol_cc < min_volume_cc:
                    continue
                xs = [c[0] for c in comp]
                ys = [c[1] for c in comp]
                zs = [c[2] for c in comp]
                axes = sorted(
                    [(max(xs) - min(xs) + 1) * dx, (max(ys) - min(ys) + 1) * dy, (max(zs) - min(zs) + 1) * dz],
                    reverse=True,
                )
                hu_vals = [float(vol[x, y, z]) for x, y, z in comp]
                mean_hu = sum(hu_vals) / len(hu_vals)
                std_hu = math.sqrt(sum((v - mean_hu) ** 2 for v in hu_vals) / len(hu_vals))
                hits.append(
                    {
                        "location": bname,
                        "bbox_coarse": (min(xs), max(xs), min(ys), max(ys), min(zs), max(zs)),
                        "centroid_coarse": (sum(xs) / len(comp), sum(ys) / len(comp), sum(zs) / len(comp)),
                        "peak_z_coarse": int(round(sum(zs) / len(comp))),
                        "max_3d_diameter_mm": round(axes[0], 2),
                        "axis_dimensions_mm": tuple(round(a, 2) for a in axes),
                        "volume_cc": round(vol_cc, 4),
                        "mean_hu": round(mean_hu, 2),
                        "std_hu": round(std_hu, 2),
                    }
                )
    except ImportError:
        nx = len(organ_label_map_coarse)
        ny = len(organ_label_map_coarse[0]) if nx else 0
        nz = len(organ_label_map_coarse[0][0]) if ny else 0
        for bid, bname in ((19, "left breast"), (20, "right breast")):
            fg_cnt = 0
            cand_py = [[[0 for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]
            any_hit = False
            for x in range(nx):
                for y in range(ny):
                    for z in range(nz):
                        if int(organ_label_map_coarse[x][y][z]) == bid:
                            fg_cnt += 1
                            v = float(volume_hu_coarse[x][y][z])
                            if 15.0 <= v <= 120.0:
                                cand_py[x][y][z] = 1
                                any_hit = True
            if fg_cnt < 16 or not any_hit:
                continue
            for comp in label_connected_components_3d(cand_py):
                vol_cc = len(comp) * vox_cc
                if vol_cc < min_volume_cc:
                    continue
                xs = [c[0] for c in comp]
                ys = [c[1] for c in comp]
                zs = [c[2] for c in comp]
                axes = sorted(
                    [(max(xs) - min(xs) + 1) * dx, (max(ys) - min(ys) + 1) * dy, (max(zs) - min(zs) + 1) * dz],
                    reverse=True,
                )
                hu_vals = [float(volume_hu_coarse[x][y][z]) for x, y, z in comp]
                mean_hu = sum(hu_vals) / len(hu_vals)
                std_hu = math.sqrt(sum((v - mean_hu) ** 2 for v in hu_vals) / len(hu_vals))
                hits.append(
                    {
                        "location": bname,
                        "bbox_coarse": (min(xs), max(xs), min(ys), max(ys), min(zs), max(zs)),
                        "centroid_coarse": (sum(xs) / len(comp), sum(ys) / len(comp), sum(zs) / len(comp)),
                        "peak_z_coarse": int(round(sum(zs) / len(comp))),
                        "max_3d_diameter_mm": round(axes[0], 2),
                        "axis_dimensions_mm": tuple(round(a, 2) for a in axes),
                        "volume_cc": round(vol_cc, 4),
                        "mean_hu": round(mean_hu, 2),
                        "std_hu": round(std_hu, 2),
                    }
                )
    return hits


class DeterministicHUCandidateDetector(Base3DDetector):
    """Adapts zero-VRAM HU biomarker panel & breast screening into standardized `CandidateFinding` items."""

    name = "deterministic_hu_biomarkers"
    target_region = "abdomen"
    requires_native_res = False

    def is_available(self) -> bool:
        return True

    def detect(
        self,
        native_ref: Optional[NativeVolumeRef],
        organ_label_map_coarse: Optional[Any],
        coarse_affine: Optional[Sequence[Sequence[float]]] = None,
        coarse_shape_xyz: Optional[Tuple[int, int, int]] = None,
        context: Optional[Dict[str, Any]] = None,
        memory_release_cb: Optional[Callable[[str], Any]] = None,
    ) -> DetectorRunOutput:
        ctx = context or {}
        organ_panel = ctx.get("organ_panel") if isinstance(ctx.get("organ_panel"), dict) else {}
        series_uid = native_ref.series_uid if native_ref is not None else str(ctx.get("series_uid") or "primary")
        module = str(ctx.get("module") or "abdomen").strip().lower()
        coarse_hu = ctx.get("volume_hu_coarse")
        coarse_spacing = tuple(float(s) for s in (ctx.get("coarse_spacing_mm") or (2.0, 2.0, 2.0)))[:3]

        def _proj_bbox_and_cent(
            bbox_c: Optional[Sequence[int]],
            cent_c: Optional[Sequence[float]],
        ) -> Tuple[Optional[Tuple[int, int, int, int, int, int]], Optional[Tuple[float, float, float]], Optional[int]]:
            if native_ref is None or coarse_affine is None:
                return None, None, None
            b_nat = (
                coarse_to_native_bbox(bbox_c, coarse_affine, native_ref.affine_4x4, native_ref.shape_xyz)
                if bbox_c is not None and len(bbox_c) == 6
                else None
            )
            c_nat = (
                tuple(round(v, 2) for v in coarse_to_native_voxel(cent_c, coarse_affine, native_ref.affine_4x4))
                if cent_c is not None and len(cent_c) >= 3
                else None
            )
            pz_nat = int(round(c_nat[2])) if c_nat is not None else None
            return b_nat, c_nat, pz_nat

        candidates: List[CandidateFinding] = []
        unable_flags: List[UnableToAssessFlag] = []
        det_conf = CalibratedConfidence(
            raw_score=None,
            calibrated_probability=None,
            calibration_method="deterministic_hu_rule",
            calibration_artifact_id="hu_rules_v4_init",
            calibration_sample_n=0,
            status="DETERMINISTIC_RULE",
        )

        # 1. Focal hepatic masses
        for idx, hm in enumerate(organ_panel.get("hepatic_mass_findings") or [], start=1):
            if not isinstance(hm, dict):
                continue
            loc = str(hm.get("subregion") or hm.get("anatomical_location") or "liver")
            reg = classify_anatomical_region(loc, "focal hepatic mass")
            bb_c = tuple(int(v) for v in hm["bbox_xyz"]) if hm.get("bbox_xyz") and len(hm["bbox_xyz"]) == 6 else None
            ce_c = tuple(float(v) for v in hm["centroid_voxel"]) if hm.get("centroid_voxel") else None
            bb_n, ce_n, pz_n = _proj_bbox_and_cent(bb_c, ce_c)
            pz_c = int(hm["slice_index"]) if hm.get("slice_index") is not None else None
            ax_d = tuple(float(v) for v in hm["axis_dimensions_mm"][:3]) if hm.get("axis_dimensions_mm") else None
            candidates.append(
                CandidateFinding(
                    finding_id=make_finding_id(reg, "focal hepatic mass", pz_n if pz_n is not None else pz_c, idx),
                    region=reg,
                    series_uid=series_uid,
                    source_detector="det_hu_hepatic_mass",
                    finding_type="focal hepatic mass",
                    anatomical_location=loc,
                    bbox_xyz_coarse=bb_c,
                    bbox_xyz_native=bb_n,
                    centroid_xyz_native=ce_n,
                    peak_z_native=pz_n,
                    peak_z_coarse=pz_c,
                    max_3d_diameter_mm=float(hm["max_3d_diameter_mm"]) if hm.get("max_3d_diameter_mm") is not None else None,
                    axis_dimensions_mm=ax_d,  # type: ignore[arg-type]
                    volume_cc=float(hm["volume_cc"]) if hm.get("volume_cc") is not None else None,
                    mean_hu=float(hm["mean_hu"]) if hm.get("mean_hu") is not None else None,
                    std_hu=float(hm["std_hu"]) if hm.get("std_hu") is not None else None,
                    hu_delta_vs_parenchyma=float(hm["hu_delta"]) if hm.get("hu_delta") is not None else None,
                    calibrated_confidence=det_conf,
                    metadata={"detail": str(hm.get("detail") or "")},
                )
            )

        # 2. Simple intra-organ cysts
        for idx, cy in enumerate(organ_panel.get("cyst_findings") or [], start=1):
            if not isinstance(cy, dict):
                continue
            loc = str(cy.get("subregion") or cy.get("organ") or "abdomen")
            ftype = str(cy.get("finding_name") or "simple cyst")
            reg = classify_anatomical_region(loc, ftype)
            pz_c = int(cy["slice_index"]) if cy.get("slice_index") is not None else None
            candidates.append(
                CandidateFinding(
                    finding_id=make_finding_id(reg, ftype, pz_c, idx),
                    region=reg,
                    series_uid=series_uid,
                    source_detector="det_hu_cyst",
                    finding_type=ftype,
                    anatomical_location=loc,
                    peak_z_coarse=pz_c,
                    max_3d_diameter_mm=float(cy["max_3d_diameter_mm"]) if cy.get("max_3d_diameter_mm") is not None else None,
                    volume_cc=float(cy["volume_cc"]) if cy.get("volume_cc") is not None else None,
                    mean_hu=float(cy["mean_hu"]) if cy.get("mean_hu") is not None else None,
                    hu_delta_vs_parenchyma=float(cy["hu_delta"]) if cy.get("hu_delta") is not None else None,
                    calibrated_confidence=det_conf,
                    metadata={"detail": str(cy.get("detail") or "")},
                )
            )

        # 3. Calcifications / calculi
        for idx, cf in enumerate(organ_panel.get("calcification_findings") or [], start=1):
            if not isinstance(cf, dict):
                continue
            loc = str(cf.get("subregion") or cf.get("organ") or "abdomen")
            ftype = str(cf.get("finding_name") or "calcification")
            reg = classify_anatomical_region(loc, ftype)
            pz_c = int(cf["slice_index"]) if cf.get("slice_index") is not None else None
            candidates.append(
                CandidateFinding(
                    finding_id=make_finding_id(reg, ftype, pz_c, idx),
                    region=reg,
                    series_uid=series_uid,
                    source_detector="det_hu_calcification",
                    finding_type=ftype,
                    anatomical_location=loc,
                    peak_z_coarse=pz_c,
                    mean_hu=float(cf["peak_hu"]) if cf.get("peak_hu") is not None else None,
                    calibrated_confidence=det_conf,
                    metadata={"detail": str(cf.get("detail") or "")},
                )
            )

        # 4. Chest screen flags (pulmonary densities / pleural fluid)
        for idx, ch in enumerate(organ_panel.get("chest_screen_flags") or [], start=1):
            if not isinstance(ch, dict):
                continue
            loc = str(ch.get("organ") or "lung").replace("_", " ")
            ftype = str(ch.get("flag_type") or "pulmonary_opacity").lower().replace("_", " ")
            pz_c = int(ch["slice_index"]) if ch.get("slice_index") is not None else None
            candidates.append(
                CandidateFinding(
                    finding_id=make_finding_id("thorax_breast_axilla", ftype, pz_c, idx),
                    region="thorax_breast_axilla",
                    series_uid=series_uid,
                    source_detector="det_hu_chest_screen",
                    finding_type=ftype,
                    anatomical_location=loc,
                    peak_z_coarse=pz_c,
                    volume_cc=float(ch["largest_volume_cc"]) if ch.get("largest_volume_cc") is not None else (
                        float(ch["volume_cc"]) if ch.get("volume_cc") is not None else None
                    ),
                    calibrated_confidence=det_conf,
                    metadata={"detail": str(ch.get("detail") or "")},
                )
            )

        # 5. Bone sclerotic focus screen -> pelvis_bones
        for idx, bf in enumerate(organ_panel.get("bone_screen_flags") or [], start=1):
            if not isinstance(bf, dict):
                continue
            loc = str(bf.get("organ") or "spine").replace("_", " ")
            pz_c = int(bf["slice_index"]) if bf.get("slice_index") is not None else None
            candidates.append(
                CandidateFinding(
                    finding_id=make_finding_id("pelvis_bones", "bone sclerotic focus", pz_c, idx),
                    region="pelvis_bones",
                    series_uid=series_uid,
                    source_detector="det_hu_bone_screen",
                    finding_type="bone sclerotic focus",
                    anatomical_location=loc,
                    peak_z_coarse=pz_c,
                    mean_hu=float(bf["peak_hu"]) if bf.get("peak_hu") is not None else None,
                    calibrated_confidence=det_conf,
                    metadata={"detail": str(bf.get("detail") or "")},
                )
            )

        # 6. Extravesical peritoneal fluid -> abdomen
        extra_fl = organ_panel.get("extravesical_peritoneal_fluid") or {}
        if isinstance(extra_fl, dict) and extra_fl.get("detected"):
            candidates.append(
                CandidateFinding(
                    finding_id=make_finding_id("abdomen", "ascites", None, 1),
                    region="abdomen",
                    series_uid=series_uid,
                    source_detector="det_hu_extravesical_fluid",
                    finding_type="ascites",
                    anatomical_location="peritoneal cavity (extravesical)",
                    volume_cc=float(extra_fl["volume_cc"]) if extra_fl.get("volume_cc") is not None else None,
                    calibrated_confidence=det_conf,
                    metadata={"detail": str(extra_fl.get("detail") or "")},
                )
            )

        # 7. Breast parenchyma focal soft-tissue screen (if segmented IDs 19/20)
        org_map_dict = organ_panel.get("organs") or {}
        has_breasts = ("breast_left" in org_map_dict) or ("breast_right" in org_map_dict)
        if has_breasts and coarse_hu is not None and organ_label_map_coarse is not None:
            for idx, bh in enumerate(
                _screen_breast_focal_masses(coarse_hu, organ_label_map_coarse, coarse_spacing), start=1  # type: ignore[arg-type]
            ):
                bb_n, ce_n, pz_n = _proj_bbox_and_cent(bh["bbox_coarse"], bh["centroid_coarse"])
                candidates.append(
                    CandidateFinding(
                        finding_id=make_finding_id("thorax_breast_axilla", "breast mass", pz_n or bh["peak_z_coarse"], idx),
                        region="thorax_breast_axilla",
                        series_uid=series_uid,
                        source_detector="det_hu_breast_mass",
                        finding_type="breast mass",
                        anatomical_location=bh["location"],
                        bbox_xyz_coarse=bh["bbox_coarse"],
                        bbox_xyz_native=bb_n,
                        centroid_xyz_native=ce_n,
                        peak_z_native=pz_n,
                        peak_z_coarse=bh["peak_z_coarse"],
                        max_3d_diameter_mm=bh["max_3d_diameter_mm"],
                        axis_dimensions_mm=bh["axis_dimensions_mm"],
                        volume_cc=bh["volume_cc"],
                        mean_hu=bh["mean_hu"],
                        std_hu=bh["std_hu"],
                        calibrated_confidence=det_conf,
                    )
                )
        elif module == "cap" and not has_breasts:
            unable_flags.append(
                UnableToAssessFlag(
                    region="thorax_breast_axilla",
                    reason_code="UNSEGMENTED_ANATOMY",
                    detail="Breast parenchyma (IDs 19/20) not present in canonical atlas for CAP scan.",
                    affected_findings=("breast mass", "chest wall involvement"),
                    mitigation_note="Enable TotalSegmentator `breasts` subtask (`--enable-breasts`) or review manually.",
                )
            )

        # 8. Contrast-phase limitation warning for non-contrast liver/solid-organ lesion screening
        phase_s = str(organ_panel.get("detected_contrast_phase") or "indeterminate").lower()
        if ("non_contrast" in phase_s or "plain" in phase_s) and module in {"abdomen", "cap"}:
            unable_flags.append(
                UnableToAssessFlag(
                    region="abdomen",
                    reason_code="CONTRAST_PHASE_INCOMPATIBLE",
                    detail="Non-contrast CT reduces sensitivity for isodense/hypovascular solid hepatic/renal lesions.",
                    affected_findings=("focal hepatic mass", "renal mass", "vascular thrombosis"),
                    mitigation_note="Consider multiphasic contrast-enhanced CT if clinically indicated and eGFR permits.",
                )
            )

        if memory_release_cb is not None:
            memory_release_cb(f"after_{self.name}")

        return DetectorRunOutput(
            detector_name=self.name,
            status="COMPLETED",
            candidates=tuple(candidates),
            unable_flags=tuple(unable_flags),
            metadata={"breasts_segmented": has_breasts, "detected_contrast_phase": phase_s},
        )


def _canonical_organ_bucket(text: str) -> str:
    tl = str(text or "").lower()
    if any(k in tl for k in ("liver", "hepatic")):
        return "liver"
    if "gallbladder" in tl or "chole" in tl:
        return "gallbladder"
    if "pancrea" in tl:
        return "pancreas"
    if "spleen" in tl or "splen" in tl:
        return "spleen"
    if ("kidney" in tl or "renal" in tl) and "left" in tl:
        return "kidney_left"
    if ("kidney" in tl or "renal" in tl) and "right" in tl:
        return "kidney_right"
    if "kidney" in tl or "renal" in tl:
        return "kidney"
    if ("lung" in tl or "pulmonary" in tl or "pleura" in tl) and "left" in tl:
        return "lung_left"
    if ("lung" in tl or "pulmonary" in tl or "pleura" in tl) and "right" in tl:
        return "lung_right"
    if "lung" in tl or "pulmonary" in tl:
        return "lung"
    if "breast" in tl and "left" in tl:
        return "breast_left"
    if "breast" in tl and "right" in tl:
        return "breast_right"
    if "breast" in tl:
        return "breast"
    if "bladder" in tl:
        return "bladder"
    if any(k in tl for k in ("spine", "sacrum", "bone", "rib", "vertebr")):
        return "bone"
    if any(k in tl for k in ("periton", "ascites")):
        return "peritoneum"
    if any(k in tl for k in ("brain", "intracranial", "ich", "subdural", "epidural")):
        return "brain"
    return "other"


def _canonical_finding_family(text: str) -> str:
    tl = str(text or "").lower()
    if "cyst" in tl:
        return "cyst"
    if any(k in tl for k in ("calcif", "calculus", "calculi", "stone", "cholelith", "nephrolith")):
        return "calcification"
    if any(k in tl for k in ("hemorrhage", "hematoma", "bleed")):
        return "hemorrhage"
    if any(k in tl for k in ("ascites", "effusion", "fluid")):
        return "fluid"
    if any(k in tl for k in ("sclerotic", "lytic", "bone lesion")):
        return "bone_lesion"
    if any(k in tl for k in ("density", "opacity", "consolidation", "ground-glass")):
        return "pulmonary_opacity"
    if any(k in tl for k in ("mass", "tumor", "nodule", "lesion", "metastas")):
        return "mass_or_nodule"
    return "other"


def _bboxes_overlap_3d(a: Optional[Sequence[int]], b: Optional[Sequence[int]]) -> bool:
    if not a or not b or len(a) < 6 or len(b) < 6:
        return False
    return (
        int(a[0]) <= int(b[1]) and int(b[0]) <= int(a[1])
        and int(a[2]) <= int(b[3]) and int(b[2]) <= int(a[3])
        and int(a[4]) <= int(b[5]) and int(b[4]) <= int(a[5])
    )


def deduplicate_canonical_findings(
    candidates: Sequence[Any] = (),
    stage4_findings: Sequence[Dict[str, Any]] = (),
    pathology_findings: Sequence[Dict[str, Any]] = (),
    verifications_by_id: Optional[Dict[str, Dict[str, Any]]] = None,
    z_tolerance: int = 6,
) -> Dict[str, Any]:
    """
    Merge overlapping v4 detector candidates, Stage 4 classifications, and pathology items into
    ONE canonical deduplicated finding queue so Impression / Findings never emit conflicting
    duplicate badges (`#pf_01 VERIFIED_FINDING` vs `#pf_02 INDETERMINATE`) for the same lesion.
    """
    ver_map = verifications_by_id if isinstance(verifications_by_id, dict) else {}
    raw_records: List[Dict[str, Any]] = []

    for c in candidates or ():
        cd = c.to_dict() if hasattr(c, "to_dict") else (dict(c) if isinstance(c, dict) else {})
        if not cd:
            continue
        fid = str(cd.get("finding_id") or "")
        src_det = str(cd.get("source_detector") or "v4_detector")
        is_recall_trigger = (src_det == "coarse_global_ml_decoder") or bool((cd.get("metadata") or {}).get("recall_trigger_only"))
        ver = ver_map.get(fid) if isinstance(ver_map.get(fid), dict) else {}
        raw_records.append(
            {
                # Dedicated native detectors (0) > Stage 4 (1) > HU pathology (2) > coarse recall triggers (3)
                "_priority": 3 if is_recall_trigger else 0,
                "finding_id": fid,
                "finding_name": str(cd.get("finding_type") or "finding").replace("_", " "),
                "anatomical_location": str(cd.get("anatomical_location") or ""),
                "region": str(cd.get("region") or classify_anatomical_region(cd.get("anatomical_location", ""), cd.get("finding_type", ""))),
                "slice_index": cd.get("peak_z_coarse") if cd.get("peak_z_coarse") is not None else cd.get("peak_z_native"),
                "bbox_xyz": cd.get("bbox_xyz_coarse"),
                "volume_cc": cd.get("volume_cc"),
                "max_3d_diameter_mm": cd.get("max_3d_diameter_mm"),
                "mean_hu": cd.get("mean_hu"),
                "supporting_models": [src_det],
                "verifier_status": str(ver.get("verifier_status") or cd.get("verifier_status") or "INDETERMINATE").upper(),
                "calibrated_confidence": cd.get("calibrated_confidence"),
                "source_raw": cd,
            }
        )

    for src_prio, seq in ((1, stage4_findings or ()), (2, pathology_findings or ())):
        for item in seq:
            if not isinstance(item, dict):
                continue
            fid = str(item.get("finding_id") or "")
            ver = ver_map.get(fid) if (fid and isinstance(ver_map.get(fid), dict)) else {}
            fname = str(item.get("finding_name") or item.get("prompt") or item.get("finding") or "finding")
            loc = str(item.get("subregion_location") or item.get("anatomical_location") or "")
            mods = item.get("supporting_models")
            mod_list = [str(m) for m in mods] if isinstance(mods, list) and mods else [str(item.get("source_model") or "deterministic_hu_detector")]
            vs = str(ver.get("verifier_status") or item.get("verifier_status") or "").upper()
            if vs not in {"VERIFIED_FINDING", "LIKELY_ARTIFACT", "INDETERMINATE", "SKIPPED"}:
                ct = str(item.get("consensus_tier") or "").upper()
                vs = "VERIFIED_FINDING" if ct in {"VERIFIED_FINDING", "HIGH_CONFIDENCE_MULTI_MODEL"} else "INDETERMINATE"
            raw_records.append(
                {
                    "_priority": src_prio,
                    "finding_id": fid,
                    "finding_name": fname,
                    "anatomical_location": loc,
                    "region": classify_anatomical_region(loc, fname),
                    "slice_index": item.get("slice_index"),
                    "bbox_xyz": (item.get("largest_lesion") or {}).get("bbox_xyz") if isinstance(item.get("largest_lesion"), dict) else item.get("bbox_xyz"),
                    "volume_cc": item.get("total_volume_cc") if item.get("total_volume_cc") is not None else item.get("volume_cc"),
                    "max_3d_diameter_mm": item.get("largest_diameter_mm") if item.get("largest_diameter_mm") is not None else item.get("max_3d_diameter_mm"),
                    "mean_hu": item.get("mean_hu"),
                    "supporting_models": mod_list,
                    "verifier_status": vs,
                    "calibrated_confidence": item.get("calibrated_confidence"),
                    "source_raw": item,
                }
            )

    raw_records.sort(key=lambda r: (r["_priority"], str(r.get("finding_id") or "zzz")))
    clusters: List[Dict[str, Any]] = []
    id_alias_map: Dict[str, str] = {}

    def _ver_rank(status: str) -> int:
        return {"LIKELY_ARTIFACT": 3, "VERIFIED_FINDING": 2, "INDETERMINATE": 1, "SKIPPED": 0}.get(status, 0)

    for idx, rec in enumerate(raw_records, start=1):
        org_b = _canonical_organ_bucket(f"{rec['anatomical_location']} {rec['finding_name']}")
        fam_b = _canonical_finding_family(rec["finding_name"])
        rec_z = rec.get("slice_index")
        rec_fid = rec.get("finding_id") or f"cf_{idx:02d}"

        match: Optional[Dict[str, Any]] = None
        for cl in clusters:
            if cl["_org_bucket"] != org_b or cl["_family"] != fam_b or cl["region"] != rec["region"]:
                continue
            cz = cl.get("slice_index")
            z_close = (rec_z is None) or (cz is None) or (abs(int(rec_z) - int(cz)) <= int(z_tolerance))
            if _bboxes_overlap_3d(cl.get("bbox_xyz"), rec.get("bbox_xyz")) or z_close:
                match = cl
                break

        if match is None:
            canon = dict(rec["source_raw"])
            canon["finding_id"] = rec_fid
            canon["finding_name"] = rec["finding_name"]
            canon["anatomical_location"] = rec["anatomical_location"]
            canon["region"] = rec["region"]
            canon["slice_index"] = int(rec_z) if rec_z is not None else None
            canon["volume_cc"] = rec["volume_cc"]
            canon["max_3d_diameter_mm"] = rec["max_3d_diameter_mm"]
            canon["mean_hu"] = rec["mean_hu"]
            canon["verifier_status"] = rec["verifier_status"]
            canon["consensus_tier"] = (
                "LIKELY_ARTIFACT_QUARANTINED"
                if rec["verifier_status"] == "LIKELY_ARTIFACT"
                else ("VERIFIED_FINDING" if rec["verifier_status"] == "VERIFIED_FINDING" else "INDETERMINATE_NEEDS_REVIEW")
            )
            canon["supporting_models"] = list(dict.fromkeys(rec["supporting_models"]))
            canon["merged_source_ids"] = [rec_fid]
            if rec["calibrated_confidence"] is not None:
                canon["calibrated_confidence"] = rec["calibrated_confidence"]
            canon["_org_bucket"] = org_b
            canon["_family"] = fam_b
            canon["bbox_xyz"] = rec.get("bbox_xyz")
            clusters.append(canon)
            id_alias_map[rec_fid] = rec_fid
        else:
            canon_fid = str(match["finding_id"])
            id_alias_map[rec_fid] = canon_fid
            if rec_fid not in match["merged_source_ids"]:
                match["merged_source_ids"].append(rec_fid)
            for sm in rec["supporting_models"]:
                if sm not in match["supporting_models"]:
                    match["supporting_models"].append(sm)
            for metric_k in ("max_3d_diameter_mm", "volume_cc", "mean_hu", "slice_index", "bbox_xyz"):
                if match.get(metric_k) is None and rec.get(metric_k) is not None:
                    match[metric_k] = rec[metric_k]
            if _ver_rank(rec["verifier_status"]) > _ver_rank(str(match.get("verifier_status") or "")):
                match["verifier_status"] = rec["verifier_status"]
                match["consensus_tier"] = (
                    "LIKELY_ARTIFACT_QUARANTINED"
                    if rec["verifier_status"] == "LIKELY_ARTIFACT"
                    else ("VERIFIED_FINDING" if rec["verifier_status"] == "VERIFIED_FINDING" else "INDETERMINATE_NEEDS_REVIEW")
                )
            if match.get("calibrated_confidence") is None and rec.get("calibrated_confidence") is not None:
                match["calibrated_confidence"] = rec["calibrated_confidence"]

    cleaned_out: List[Dict[str, Any]] = []
    for cl in clusters:
        cl.pop("_org_bucket", None)
        cl.pop("_family", None)
        cl.pop("bbox_xyz", None)
        cleaned_out.append(cl)
    return {"canonical_findings": cleaned_out, "id_alias_map": id_alias_map}
