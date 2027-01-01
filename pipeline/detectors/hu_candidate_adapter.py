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
