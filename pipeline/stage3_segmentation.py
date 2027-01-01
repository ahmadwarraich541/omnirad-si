"""
Decoupled Stage 3 — Targeted 3D Segmentation & Connected-Component Refinement (`pipeline/stage3_segmentation.py`, v3.0).

Takes candidate abnormality proposals from Stage 2 (`stage2_detections.json`) and refines
3D lesion boundaries via:
  1. VISTA-3D Interactive Point-Prompted Mode (`points` + `point_labels` seeded from the
     candidate centroid + negative background boundary points in original image space, `B=1`)
     or nnU-Net v2 / TotalSegmentator ROI mask when available.
  2. 26-connected 3D Connected-Component Analysis (`pipeline/lesion_analysis.py`).
  3. Host-organ spatial containment (+3 mm margin), minimum discrete lesion volume filter
     (`0.15 cc` cysts/stones; `0.30 cc` solid tumors), hard geometric sanity guard, and the
     Whole-Organ False-Positive Rejection Gate (`>65%` vol and `<8 HU` delta).

Emits `stage3_segmentations.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pipeline.hu_biomarkers import DEFAULT_ORGAN_ID_TO_NAME
from pipeline.lesion_analysis import analyze_pathology_components


def build_vista3d_point_prompts(
    candidate_bbox: Optional[Sequence[int]],
    seed_centroid_xyz: Sequence[float],
    volume_shape: Tuple[int, int, int],
    margin_voxels: int = 3,
) -> Dict[str, Any]:
    """
    Construct VISTA-3D interactive point prompts (`B=1` in original image space):
      - Foreground point (`label=1`) at `seed_centroid_xyz`
      - Up to 6 negative background boundary points (`label=0`) just outside `candidate_bbox`
    """
    nx, ny, nz = [int(v) for v in volume_shape]
    cx = float(min(max(seed_centroid_xyz[0], 0.0), max(nx - 1, 0)))
    cy = float(min(max(seed_centroid_xyz[1], 0.0), max(ny - 1, 0)))
    cz = float(min(max(seed_centroid_xyz[2], 0.0), max(nz - 1, 0)))

    points: List[List[float]] = [[cx, cy, cz]]
    labels: List[int] = [1]

    if candidate_bbox and len(candidate_bbox) == 6:
        xmin, xmax, ymin, ymax, zmin, zmax = [int(v) for v in candidate_bbox]
    else:
        xmin, xmax = max(0, int(round(cx)) - 2), min(nx - 1, int(round(cx)) + 2)
        ymin, ymax = max(0, int(round(cy)) - 2), min(ny - 1, int(round(cy)) + 2)
        zmin, zmax = max(0, int(round(cz)) - 2), min(nz - 1, int(round(cz)) + 2)

    neg_candidates = [
        [max(0.0, float(xmin - margin_voxels)), cy, cz],
        [min(float(max(nx - 1, 0)), float(xmax + margin_voxels)), cy, cz],
        [cx, max(0.0, float(ymin - margin_voxels)), cz],
        [cx, min(float(max(ny - 1, 0)), float(ymax + margin_voxels)), cz],
        [cx, cy, max(0.0, float(zmin - margin_voxels))],
        [cx, cy, min(float(max(nz - 1, 0)), float(zmax + margin_voxels))],
    ]
    for pt in neg_candidates:
        if [round(pt[0], 2), round(pt[1], 2), round(pt[2], 2)] != [round(cx, 2), round(cy, 2), round(cz, 2)]:
            points.append(pt)
            labels.append(0)

    return {
        "batch_size": 1,
        "coordinate_space": "original_image_voxel_xyz",
        "points": points,
        "point_labels": labels,
    }


def _create_seed_sphere_mask(
    volume_shape: Tuple[int, int, int],
    centroid_xyz: Sequence[float],
    radius_voxels: Tuple[int, int, int] = (3, 3, 2),
    volume_hu: Optional[Any] = None,
    prompt: str = "",
) -> Any:
    """
    Build an initial 3D mask around `centroid_xyz`. When `volume_hu` is supplied for
    calcifications/cysts, keeps only HU-matching voxels in the local neighborhood so
    adjacent normal parenchyma does not dilute calcification peak HU or cyst fluid HU.
    """
    nx, ny, nz = volume_shape
    cx, cy, cz = int(round(centroid_xyz[0])), int(round(centroid_xyz[1])), int(round(centroid_xyz[2]))
    rx, ry, rz = radius_voxels
    pl = prompt.lower()
    is_calc = any(k in pl for k in ("calcif", "stone", "calcul"))
    is_cyst = "cyst" in pl

    def _matches_hu(hu_val: float) -> bool:
        if is_calc:
            return hu_val >= 130.0
        if is_cyst:
            return -10.0 <= hu_val <= 22.0
        return True

    xs = range(max(0, cx - rx), min(nx, cx + rx + 1))
    ys = range(max(0, cy - ry), min(ny, cy + ry + 1))
    zs = range(max(0, cz - rz), min(nz, cz + rz + 1))

    try:
        import numpy as np

        m = np.zeros((nx, ny, nz), dtype=bool)
        s_x = slice(max(0, cx - rx), min(nx, cx + rx + 1))
        s_y = slice(max(0, cy - ry), min(ny, cy + ry + 1))
        s_z = slice(max(0, cz - rz), min(nz, cz + rz + 1))
        if volume_hu is not None and (is_calc or is_cyst):
            sub_hu = np.asarray(volume_hu, dtype=np.float32)[s_x, s_y, s_z]
            cond = (sub_hu >= 130.0) if is_calc else ((sub_hu >= -10.0) & (sub_hu <= 22.0))
            m[s_x, s_y, s_z] = cond
        else:
            m[s_x, s_y, s_z] = True
        return m
    except ImportError:
        m = [[[False for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]
        for x in xs:
            for y in ys:
                for z in zs:
                    if volume_hu is not None and (is_calc or is_cyst):
                        if _matches_hu(float(volume_hu[x][y][z])):
                            m[x][y][z] = True
                    else:
                        m[x][y][z] = True
        return m


def _compute_liver_hypodense_upper_hu(
    volume_hu: Any,
    organ_label_map: Optional[Any],
    fallback_hu: float = 60.0,
) -> float:
    """Compute healthy liver parenchymal median - max(25, 1.5*IQR) for focal hypodense segmentation."""
    if organ_label_map is None:
        return float(fallback_hu)
    try:
        import numpy as np

        vol_arr = np.asarray(volume_hu, dtype=np.float32)
        org_arr = np.asarray(organ_label_map, dtype=np.int32)
        lvals = vol_arr[(org_arr == 1) & (vol_arr >= -20.0)]
        if lvals.size < 16:
            return float(fallback_hu)
        p25, p50, p75 = [float(x) for x in np.percentile(lvals, [25.0, 50.0, 75.0])]
        iqr = max(0.0, p75 - p25)
        return float(p50 - max(25.0, 1.5 * iqr))
    except ImportError:
        nx, ny, nz = _get_shape_3d(volume_hu)
        lvals_py: List[float] = []
        for x in range(nx):
            for y in range(ny):
                for z in range(nz):
                    if int(organ_label_map[x][y][z]) == 1:
                        v = float(volume_hu[x][y][z])
                        if v >= -20.0:
                            lvals_py.append(v)
        if len(lvals_py) < 16:
            return float(fallback_hu)
        lvals_py.sort()
        n = len(lvals_py)
        p25 = lvals_py[int(0.25 * (n - 1))]
        p50 = lvals_py[int(0.50 * (n - 1))]
        p75 = lvals_py[int(0.75 * (n - 1))]
        iqr = max(0.0, p75 - p25)
        return float(p50 - max(25.0, 1.5 * iqr))


def _create_hepatic_mass_bbox_mask(
    volume_shape: Tuple[int, int, int],
    bbox_xyz: Optional[Sequence[int]],
    centroid_xyz: Optional[Sequence[float]],
    volume_hu: Any,
    organ_label_map: Optional[Any],
    upper_hu: float,
    existing_mask: Optional[Any] = None,
) -> Any:
    """
    Build or union an intra-hepatic hypodense solid lesion mask (`12.0 <= HU <= upper_hu`)
    constrained to `bbox_xyz` and the liver mask (`organ_id == 1`).
    """
    nx, ny, nz = volume_shape
    if bbox_xyz and len(bbox_xyz) == 6:
        xmin, xmax, ymin, ymax, zmin, zmax = [int(v) for v in bbox_xyz]
        x0, x1 = max(0, xmin), min(nx, xmax + 1)
        y0, y1 = max(0, ymin), min(ny, ymax + 1)
        z0, z1 = max(0, zmin), min(nz, zmax + 1)
    elif centroid_xyz is not None:
        cx, cy, cz = int(round(centroid_xyz[0])), int(round(centroid_xyz[1])), int(round(centroid_xyz[2]))
        x0, x1 = max(0, cx - 6), min(nx, cx + 7)
        y0, y1 = max(0, cy - 6), min(ny, cy + 7)
        z0, z1 = max(0, cz - 5), min(nz, cz + 6)
    else:
        return existing_mask

    try:
        import numpy as np

        out = np.asarray(existing_mask, dtype=bool).copy() if existing_mask is not None else np.zeros((nx, ny, nz), dtype=bool)
        vol_arr = np.asarray(volume_hu, dtype=np.float32)
        sub_hu = vol_arr[x0:x1, y0:y1, z0:z1]
        cond = (sub_hu >= 12.0) & (sub_hu <= float(upper_hu))
        if organ_label_map is not None:
            org_arr = np.asarray(organ_label_map, dtype=np.int32)
            cond = cond & (org_arr[x0:x1, y0:y1, z0:z1] == 1)
        out[x0:x1, y0:y1, z0:z1] |= cond
        return out
    except ImportError:
        if existing_mask is not None:
            out_py = [[[bool(existing_mask[x][y][z]) for z in range(nz)] for y in range(ny)] for x in range(nx)]
        else:
            out_py = [[[False for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]
        for x in range(x0, x1):
            for y in range(y0, y1):
                for z in range(z0, z1):
                    if organ_label_map is not None and int(organ_label_map[x][y][z]) != 1:
                        continue
                    v = float(volume_hu[x][y][z])
                    if 12.0 <= v <= float(upper_hu):
                        out_py[x][y][z] = True
        return out_py


def _get_shape_3d(vol: Any) -> Tuple[int, int, int]:
    if hasattr(vol, "shape"):
        return (int(vol.shape[0]), int(vol.shape[1]), int(vol.shape[2]))
    nx = len(vol)
    ny = len(vol[0]) if nx else 0
    nz = len(vol[0][0]) if ny else 0
    return (nx, ny, nz)


def run_stage3_segmentation(
    volume_hu: Any,
    organ_label_map: Optional[Any],
    spacing_mm: Tuple[float, float, float],
    stage2_candidates: Sequence[Dict[str, Any]],
    candidate_masks: Optional[Dict[str, Any]] = None,
    vista3d_adapter: Optional[Any] = None,
    min_lesion_cc_override: Optional[float] = None,
    output_json_path: Optional[str | Path] = None,
    phase_hu_volumes: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Execute Stage 3 targeted segmentation refinement & 3D connected-component analysis across
    candidate prompts and masks, applying all v2.6 spatial & whole-organ rejection gates.
    Returns the `stage3_segmentations.json` contract alongside in-memory `_verified_masks`.
    """
    vol_shape = _get_shape_3d(volume_hu)
    masks_by_prompt: Dict[str, Any] = dict(candidate_masks or {})
    point_prompts_built: Dict[str, Any] = {}
    cand_subregion_map: Dict[str, str] = {}
    non_contrast_vol = (
        phase_hu_volumes.get("non_contrast")
        if isinstance(phase_hu_volumes, dict)
        else None
    )
    hepatic_eval_vol = volume_hu
    if isinstance(phase_hu_volumes, dict):
        for pkey in ("portal_venous", "arterial", "delayed"):
            if phase_hu_volumes.get(pkey) is not None:
                hepatic_eval_vol = phase_hu_volumes[pkey]
                break
    hepatic_upper_hu_cache: Optional[float] = None

    # Optionally refine seed-only candidates with VISTA-3D interactive point prompts
    for cand in stage2_candidates:
        if not isinstance(cand, dict):
            continue
        prompt = str(cand.get("prompt_or_type") or "").strip()
        cid = str(cand.get("candidate_id") or "")
        cand_subreg = str(
            cand.get("subregion")
            or (str(cand.get("target_organ") or "").replace("_", " ").strip())
        ).strip()
        if prompt and cand_subreg and cand_subreg.lower() != "unspecified":
            cand_subregion_map.setdefault(prompt, cand_subreg)
        centroid = cand.get("seed_centroid_xyz")
        if centroid is not None:
            pt_spec = build_vista3d_point_prompts(cand.get("bbox_xyz"), centroid, vol_shape)
            point_prompts_built[cid or prompt] = pt_spec
            if vista3d_adapter is not None and prompt not in masks_by_prompt:
                try:
                    v_res = vista3d_adapter.infer_point_prompted(
                        volume_hu=volume_hu,
                        points_xyz=pt_spec["points"],
                        point_labels=pt_spec["point_labels"],
                    )
                    if v_res.get("status") == "COMPLETED" and v_res.get("mask") is not None:
                        masks_by_prompt[prompt] = v_res["mask"]
                except Exception:
                    pass

        # Union deterministic focal hepatic mass candidates across all detected foci inside the liver
        pl_cand = prompt.lower()
        is_hepatic_mass_cand = pl_cand in {"focal hepatic mass", "hepatic mass", "focal hepatic lesion"}
        if prompt and cand.get("source") == "deterministic_hu" and is_hepatic_mass_cand:
            if hepatic_upper_hu_cache is None:
                est_hu = cand.get("estimated_mean_hu")
                fb = float(est_hu) + 18.0 if est_hu is not None else 60.0
                hepatic_upper_hu_cache = _compute_liver_hypodense_upper_hu(
                    hepatic_eval_vol, organ_label_map, fallback_hu=fb
                )
            masks_by_prompt[prompt] = _create_hepatic_mass_bbox_mask(
                volume_shape=vol_shape,
                bbox_xyz=cand.get("bbox_xyz"),
                centroid_xyz=centroid,
                volume_hu=hepatic_eval_vol,
                organ_label_map=organ_label_map,
                upper_hu=hepatic_upper_hu_cache,
                existing_mask=masks_by_prompt.get(prompt),
            )
            continue

        # Ensure deterministic cyst/calcification candidates have a minimal seed mask if none supplied
        if prompt and prompt not in masks_by_prompt and centroid is not None and cand.get("source") == "deterministic_hu":
            is_calc_p = any(k in pl_cand for k in ("calcif", "stone", "calcul"))
            seed_hu = non_contrast_vol if (is_calc_p and non_contrast_vol is not None) else volume_hu
            masks_by_prompt[prompt] = _create_seed_sphere_mask(
                vol_shape, centroid, volume_hu=seed_hu, prompt=prompt
            )

    verified_lesions: List[Dict[str, Any]] = []
    rejected_candidates: List[Dict[str, Any]] = []
    verified_masks: Dict[str, Any] = {}

    for prompt, raw_mask in masks_by_prompt.items():
        if raw_mask is None:
            continue
        pl = prompt.lower()
        is_calc_p = any(k in pl for k in ("calcif", "stone", "calcul"))
        is_hep_mass_p = pl in {"focal hepatic mass", "hepatic mass", "focal hepatic lesion"}
        if is_calc_p and non_contrast_vol is not None:
            eval_vol = non_contrast_vol
        elif is_hep_mass_p:
            eval_vol = hepatic_eval_vol
        else:
            eval_vol = volume_hu
        eff_min_cc = (
            min_lesion_cc_override
            if min_lesion_cc_override is not None
            else (0.05 if is_calc_p else None)
        )
        comp_analysis = analyze_pathology_components(
            prompt=prompt,
            binary_mask=raw_mask,
            volume_hu=eval_vol,
            spacing_mm=spacing_mm,
            organ_label_map=organ_label_map,
            organ_id_to_name=DEFAULT_ORGAN_ID_TO_NAME,
            min_lesion_cc=eff_min_cc,
        )
        # Backfill resolved subregion from Stage 2 if component localization fell back to unspecified
        hint_subreg = cand_subregion_map.get(prompt)
        if hint_subreg:
            if not comp_analysis.get("anatomical_subregion") or comp_analysis.get("anatomical_subregion") == "unspecified CT region":
                comp_analysis["anatomical_subregion"] = hint_subreg
            if not comp_analysis.get("anatomical_location") or comp_analysis.get("anatomical_location") == "unspecified CT region":
                comp_analysis["anatomical_location"] = f"within {hint_subreg}"
            largest_comp = comp_analysis.get("largest_lesion")
            if isinstance(largest_comp, dict) and (
                not largest_comp.get("anatomical_subregion")
                or largest_comp.get("anatomical_subregion") == "unspecified CT region"
            ):
                largest_comp["anatomical_subregion"] = hint_subreg
        plausible = bool(comp_analysis.get("plausible"))
        if plausible and int(comp_analysis.get("lesion_count", 0)) > 0:
            verified_masks[prompt] = comp_analysis.get("filtered_mask")
            # Strip binary 3D mask before JSON serialization
            record = {k: v for k, v in comp_analysis.items() if k != "filtered_mask"}
            record["prompt"] = prompt
            verified_lesions.append(record)
        else:
            record = {k: v for k, v in comp_analysis.items() if k != "filtered_mask"}
            record["prompt"] = prompt
            reasons = comp_analysis.get("rejection_reasons") or []
            if any("whole_organ_fallback_rejected" in str(r) for r in reasons):
                record["status"] = "whole_organ_fallback_rejected"
            rejected_candidates.append(record)

    contract = {
        "schema_version": "3.0",
        "stage": "stage3_segmentations",
        "status": "COMPLETED",
        "point_prompts_prepared": len(point_prompts_built),
        "verified_lesion_groups": len(verified_lesions),
        "rejected_candidate_groups": len(rejected_candidates),
        "verified_lesions": verified_lesions,
        "rejected_candidates": rejected_candidates,
    }

    if output_json_path is not None:
        dest = Path(output_json_path).expanduser().resolve()
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(contract, indent=2), encoding="utf-8")

    return {**contract, "_verified_masks": verified_masks}
