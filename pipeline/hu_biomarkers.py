"""
Deterministic Quantitative Multi-Organ HU Biomarkers, Contrast Phase Estimation,
Calcification/Cyst Detectors & Pathology Plausibility Gate (`pipeline/hu_biomarkers.py`, v2.6).

Zero-VRAM deterministic radiological detectors computed directly from raw CT HU +
MONAI `wholeBody_ct_segmentation` multi-organ masks:
  1. Auto CT Contrast-Phase Estimation (`non_contrast (plain)` / `arterial` / `portal_venous / venous`).
  2. Intra-Organ Calcification & Calculus Detector (`>= 130 HU` in pancreas, kidneys, gallbladder, liver).
  3. Deterministic Intra-Organ Cyst / Simple Hypodense Lesion Detector (6–25+ mm fluid-range foci).
  4. Organ Morphometry & Diffuse Disease Flags:
       - Hepatic steatosis, hepatomegaly (>2000 cc / CC >160 mm), splenomegaly (>350 cc / >130 mm)
       - Pancreatic atrophy (<45 cc or volume loss + calcifications)
       - Urinary bladder distension & exact z-slice bounds (`bladder_z_min..bladder_z_max`)
       - Intra-osseous sclerotic bone focus screen (`> 600 HU` in spine/sacrum)
       - Lung/chest consolidation/nodule/cavity/pleural fluid screen when lungs are in FOV
       - Extravesical peritoneal fluid check for cross-verifying MedGemma ascites alerts
  5. Pathology HU Plausibility Gate (also integrated with `pipeline/lesion_analysis.py`).

Supports both NumPy/SciPy 3D arrays (Colab GPU runtime) and pure-Python nested lists
(offline Windows unit tests). Zero fabricated values or synthetic biomarkers.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pipeline.lesion_analysis import (
    clean_location_phrase,
    compute_subregion_from_bbox,
    label_connected_components_3d,
)


# Physical Hounsfield Unit plausibility ranges per clinical pathology prompt
PATHOLOGY_HU_RULES: Dict[str, Dict[str, Any]] = {
    "liver cyst": {"min_mean_hu": -15.0, "max_mean_hu": 45.0, "category": "fluid_or_cyst"},
    "hepatic cyst": {"min_mean_hu": -15.0, "max_mean_hu": 45.0, "category": "fluid_or_cyst"},
    "kidney cyst": {"min_mean_hu": -15.0, "max_mean_hu": 45.0, "category": "fluid_or_cyst"},
    "pancreatic cyst": {"min_mean_hu": -15.0, "max_mean_hu": 45.0, "category": "fluid_or_cyst"},
    "ascites": {"min_mean_hu": -15.0, "max_mean_hu": 45.0, "category": "fluid_or_cyst"},
    "pleural effusion": {"min_mean_hu": -15.0, "max_mean_hu": 45.0, "category": "fluid_or_cyst"},
    "pericardial effusion": {"min_mean_hu": -15.0, "max_mean_hu": 45.0, "category": "fluid_or_cyst"},
    "hydrocephalus": {"min_mean_hu": -15.0, "max_mean_hu": 35.0, "category": "fluid_or_cyst"},
    "liver tumor": {"min_mean_hu": 10.0, "max_mean_hu": 150.0, "category": "solid_lesion"},
    "kidney tumor": {"min_mean_hu": 10.0, "max_mean_hu": 150.0, "category": "solid_lesion"},
    "pancreatic tumor": {"min_mean_hu": 10.0, "max_mean_hu": 150.0, "category": "solid_lesion"},
    "lung tumor": {"min_mean_hu": -150.0, "max_mean_hu": 150.0, "category": "solid_lesion"},
    "lung consolidation": {"min_mean_hu": -350.0, "max_mean_hu": 120.0, "category": "pulmonary_consolidation"},
    "lymph node enlargement": {"min_mean_hu": 5.0, "max_mean_hu": 150.0, "category": "lymphadenopathy"},
    "brain tumor": {"min_mean_hu": 10.0, "max_mean_hu": 150.0, "category": "solid_lesion"},
    "brain edema": {"min_mean_hu": 5.0, "max_mean_hu": 35.0, "category": "edema"},
    "lung nodule": {"min_mean_hu": -650.0, "max_mean_hu": 150.0, "category": "pulmonary_nodule"},
    "brain hemorrhage": {"min_mean_hu": 35.0, "max_mean_hu": 100.0, "category": "hemorrhage"},
    "intracranial hemorrhage": {"min_mean_hu": 35.0, "max_mean_hu": 100.0, "category": "hemorrhage"},
    "gallstone": {"min_p90_hu": 120.0, "category": "calcification_or_stone"},
    "renal calculus": {"min_p90_hu": 120.0, "category": "calcification_or_stone"},
    "pneumothorax": {"max_mean_hu": -500.0, "category": "air_collection"},
}

DEFAULT_ORGAN_ID_TO_NAME: Dict[int, str] = {
    1: "liver",
    2: "spleen",
    3: "kidney_right",
    4: "kidney_left",
    5: "pancreas",
    6: "gallbladder",
    7: "stomach",
    8: "aorta",
    9: "inferior_vena_cava",
    10: "portal_vein_and_splenic_vein",
    11: "lung_right",
    12: "lung_left",
    13: "heart",
    14: "esophagus",
    15: "colon",
    16: "urinary_bladder",
    17: "spine",
    18: "sacrum",
    19: "breast_left",
    20: "breast_right",
}


def _lookup_hu_rule(prompt: str) -> Tuple[str, Dict[str, Any]]:
    norm = " ".join(prompt.strip().lower().replace("_", " ").replace("-", " ").split())
    if norm in PATHOLOGY_HU_RULES:
        return norm, PATHOLOGY_HU_RULES[norm]
    if any(k in norm for k in ("cyst", "ascites", "effusion", "fluid", "hydrocephalus")):
        return norm, {"min_mean_hu": -15.0, "max_mean_hu": 45.0, "category": "fluid_or_cyst"}
    if any(k in norm for k in ("stone", "calculus", "calcif")):
        return norm, {"min_p90_hu": 120.0, "category": "calcification_or_stone"}
    if "pneumothorax" in norm:
        return norm, {"max_mean_hu": -500.0, "category": "air_collection"}
    if "hemorrhage" in norm:
        return norm, {"min_mean_hu": 35.0, "max_mean_hu": 100.0, "category": "hemorrhage"}
    if "consolidation" in norm:
        return norm, {"min_mean_hu": -350.0, "max_mean_hu": 120.0, "category": "pulmonary_consolidation"}
    if "nodule" in norm and "lung" in norm:
        return norm, {"min_mean_hu": -650.0, "max_mean_hu": 150.0, "category": "pulmonary_nodule"}
    if any(k in norm for k in ("tumor", "mass", "lesion", "metastasis", "carcinoma", "lymph")):
        return norm, {"min_mean_hu": 10.0, "max_mean_hu": 150.0, "category": "solid_lesion"}
    return norm, {"min_mean_hu": -950.0, "max_mean_hu": 2000.0, "category": "general"}


def _quantile_sorted(sorted_vals: Sequence[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 1:
        return float(sorted_vals[0])
    pos = max(0.0, min(1.0, q)) * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    frac = pos - lo
    return float(sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac)


def _iter_masked_coords_and_values(
    volume_hu: Any,
    binary_mask: Any,
) -> Tuple[List[float], List[Tuple[int, int, int]]]:
    vals: List[float] = []
    coords: List[Tuple[int, int, int]] = []
    for x_idx, (v_x, m_x) in enumerate(zip(volume_hu, binary_mask)):
        for y_idx, (v_y, m_y) in enumerate(zip(v_x, m_x)):
            for z_idx, (v_val, m_val) in enumerate(zip(v_y, m_y)):
                if float(m_val) > 0.0:
                    vals.append(float(v_val))
                    coords.append((x_idx, y_idx, z_idx))
    return vals, coords


def _erode_mask_1vox(binary_mask: Any) -> Any:
    """Erode a 3D binary mask by 1 voxel (6-connected) only if interior survives."""
    try:
        import numpy as np
        from scipy import ndimage

        m = np.asarray(binary_mask) > 0
        if int(m.sum()) < 27:
            return m
        eroded = ndimage.binary_erosion(m, iterations=1, border_value=0)
        return eroded if int(eroded.sum()) >= 8 else m
    except ImportError:
        nx = len(binary_mask)
        ny = len(binary_mask[0]) if nx else 0
        nz = len(binary_mask[0][0]) if ny else 0
        fg_count = sum(
            1
            for x in range(nx)
            for y in range(ny)
            for z in range(nz)
            if float(binary_mask[x][y][z]) > 0.0
        )
        if fg_count < 27:
            return binary_mask
        eroded_py = [[[0 for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]
        kept = 0
        for x in range(1, nx - 1):
            for y in range(1, ny - 1):
                for z in range(1, nz - 1):
                    if (
                        float(binary_mask[x][y][z]) > 0.0
                        and float(binary_mask[x - 1][y][z]) > 0.0
                        and float(binary_mask[x + 1][y][z]) > 0.0
                        and float(binary_mask[x][y - 1][z]) > 0.0
                        and float(binary_mask[x][y + 1][z]) > 0.0
                        and float(binary_mask[x][y][z - 1]) > 0.0
                        and float(binary_mask[x][y][z + 1]) > 0.0
                    ):
                        eroded_py[x][y][z] = 1
                        kept += 1
        return eroded_py if kept >= 8 else binary_mask


def compute_hu_statistics(volume_hu: Any, binary_mask: Any) -> Dict[str, Optional[float]]:
    """Compute exact CT HU intensity distribution statistics inside `binary_mask`."""
    try:
        import numpy as np

        vol = np.asarray(volume_hu, dtype=np.float32)
        mask = np.asarray(binary_mask) > 0
        if vol.shape != mask.shape:
            raise ValueError(f"HU volume shape {vol.shape} != mask shape {mask.shape}.")
        vox = int(mask.sum())
        if vox == 0:
            return {
                "voxel_count": 0,
                "mean_hu": None,
                "median_hu": None,
                "std_hu": None,
                "p10_hu": None,
                "p25_hu": None,
                "p75_hu": None,
                "p90_hu": None,
                "iqr_hu": None,
                "high_attenuation_gt180_voxels": 0,
            }
        masked_vals = vol[mask]
        p10, p25, p50, p75, p90 = np.percentile(masked_vals, [10.0, 25.0, 50.0, 75.0, 90.0])
        high_vox = int((masked_vals > 180.0).sum())
        return {
            "voxel_count": vox,
            "mean_hu": round(float(np.mean(masked_vals)), 2),
            "median_hu": round(float(p50), 2),
            "std_hu": round(float(np.std(masked_vals)), 2),
            "p10_hu": round(float(p10), 2),
            "p25_hu": round(float(p25), 2),
            "p75_hu": round(float(p75), 2),
            "p90_hu": round(float(p90), 2),
            "iqr_hu": round(float(p75 - p25), 2),
            "high_attenuation_gt180_voxels": high_vox,
        }
    except ImportError:
        vals, _ = _iter_masked_coords_and_values(volume_hu, binary_mask)
        vox = len(vals)
        if vox == 0:
            return {
                "voxel_count": 0,
                "mean_hu": None,
                "median_hu": None,
                "std_hu": None,
                "p10_hu": None,
                "p25_hu": None,
                "p75_hu": None,
                "p90_hu": None,
                "iqr_hu": None,
                "high_attenuation_gt180_voxels": 0,
            }
        s = sorted(vals)
        mean_v = sum(s) / vox
        var_v = sum((x - mean_v) ** 2 for x in s) / vox
        p10 = _quantile_sorted(s, 0.10)
        p25 = _quantile_sorted(s, 0.25)
        p50 = _quantile_sorted(s, 0.50)
        p75 = _quantile_sorted(s, 0.75)
        p90 = _quantile_sorted(s, 0.90)
        high_vox = sum(1 for x in s if x > 180.0)
        return {
            "voxel_count": vox,
            "mean_hu": round(mean_v, 2),
            "median_hu": round(p50, 2),
            "std_hu": round(math.sqrt(var_v), 2),
            "p10_hu": round(p10, 2),
            "p25_hu": round(p25, 2),
            "p75_hu": round(p75, 2),
            "p90_hu": round(p90, 2),
            "iqr_hu": round(p75 - p25, 2),
            "high_attenuation_gt180_voxels": high_vox,
        }


def _compute_geometry_from_coords(
    coords: Sequence[Tuple[int, int, int]],
    spacing_mm: Tuple[float, float, float],
) -> Dict[str, Any]:
    vox = len(coords)
    if vox == 0:
        return {
            "voxel_count": 0,
            "volume_cc": 0.0,
            "max_3d_diameter_mm": 0.0,
            "max_axial_diameter_mm": 0.0,
            "craniocaudal_mm": 0.0,
            "centroid_z": None,
            "bbox": None,
        }
    dx, dy, dz = float(spacing_mm[0]), float(spacing_mm[1]), float(spacing_mm[2])
    vol_cc = round((vox * dx * dy * dz) / 1000.0, 4)
    cent_z = round(sum(c[2] for c in coords) / vox, 2)

    xs = [c[0] for c in coords]
    ys = [c[1] for c in coords]
    zs = [c[2] for c in coords]
    x_span = (max(xs) - min(xs) + 1) * dx
    y_span = (max(ys) - min(ys) + 1) * dy
    z_span = (max(zs) - min(zs) + 1) * dz
    max_3d = round(math.sqrt(x_span ** 2 + y_span ** 2 + z_span ** 2), 2)
    max_ax = round(math.sqrt(x_span ** 2 + y_span ** 2), 2)
    return {
        "voxel_count": vox,
        "volume_cc": vol_cc,
        "max_3d_diameter_mm": max_3d,
        "max_axial_diameter_mm": max_ax,
        "craniocaudal_mm": round(z_span, 2),
        "centroid_z": cent_z,
        "bbox": (min(xs), max(xs), min(ys), max(ys), min(zs), max(zs)),
    }


def estimate_ct_contrast_phase(
    organs: Dict[str, Dict[str, Any]],
    series_description: Optional[str] = None,
    study_description: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Estimate CT contrast phase deterministically from aortic/portal/IVC Hounsfield Units
    plus optional DICOM SeriesDescription/StudyDescription hints.
    """
    aorta_hu = (organs.get("aorta") or {}).get("mean_hu")
    portal_hu = (organs.get("portal_vein_and_splenic_vein") or {}).get("mean_hu")
    ivc_hu = (organs.get("inferior_vena_cava") or {}).get("mean_hu")
    desc_text = f"{series_description or ''} {study_description or ''}".lower()

    venous_hu_vals = [float(v) for v in (portal_hu, ivc_hu) if v is not None]
    max_venous_hu = max(venous_hu_vals) if venous_hu_vals else None

    phase = "indeterminate"
    basis = "insufficient vascular HU data"

    if aorta_hu is not None:
        a_val = float(aorta_hu)
        if a_val < 65.0 and (max_venous_hu is None or max_venous_hu < 75.0):
            phase = "non_contrast (plain)"
            basis = f"aorta mean={a_val:.1f} HU (<65 HU)"
        elif a_val >= 180.0:
            phase = "arterial"
            basis = f"aorta mean={a_val:.1f} HU (>=180 HU)"
        elif 85.0 <= a_val < 180.0 or (max_venous_hu is not None and max_venous_hu >= 85.0):
            phase = "portal_venous / venous"
            basis = f"aorta mean={a_val:.1f} HU" + (
                f", portal/IVC={max_venous_hu:.1f} HU" if max_venous_hu is not None else ""
            )
        else:
            phase = "delayed / low-contrast"
            basis = f"aorta mean={a_val:.1f} HU (65-85 HU)"
    elif max_venous_hu is not None:
        if max_venous_hu >= 85.0:
            phase = "portal_venous / venous"
            basis = f"portal/IVC mean={max_venous_hu:.1f} HU"
        elif max_venous_hu < 65.0:
            phase = "non_contrast (plain)"
            basis = f"portal/IVC mean={max_venous_hu:.1f} HU (<65 HU)"

    if phase == "indeterminate" and desc_text.strip():
        if any(k in desc_text for k in ("plain", "non-contrast", "noncontrast", "ncct", "w/o")):
            phase = "non_contrast (plain)"
            basis = "DICOM series/study description"
        elif "arterial" in desc_text or "cta" in desc_text:
            phase = "arterial"
            basis = "DICOM series/study description"
        elif any(k in desc_text for k in ("portal", "venous", "pv", "cect", "contrast")):
            phase = "portal_venous / venous"
            basis = "DICOM series/study description"

    return {
        "detected_contrast_phase": phase,
        "basis": basis,
        "aorta_mean_hu": aorta_hu,
        "portal_mean_hu": portal_hu,
        "ivc_mean_hu": ivc_hu,
    }


def _extract_organ_mask(organ_label_map: Any, oid: int) -> Any:
    try:
        import numpy as np

        return (np.asarray(organ_label_map, dtype=np.int32) == oid)
    except ImportError:
        return [
            [[1 if int(v) == oid else 0 for v in row_y] for row_y in plane_x]
            for plane_x in organ_label_map
        ]


def _get_val_3d(vol: Any, x: int, y: int, z: int) -> float:
    return float(vol[x, y, z]) if hasattr(vol, "shape") else float(vol[x][y][z])


def detect_intra_organ_calcifications(
    volume_hu: Any,
    organ_label_map: Any,
    spacing_mm: Tuple[float, float, float],
    organs: Dict[str, Dict[str, Any]],
    phase_hu_volumes: Optional[Dict[str, Any]] = None,
    suppressed_out: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """
    Zero-VRAM deterministic detector for intra-organ calcifications and calculi (`>= 130 HU`)
    in pancreas (eroded by 1 voxel), kidneys (`>= 150 HU` peak), gallbladder, and liver.
    When a co-registered `non_contrast` volume is supplied in `phase_hu_volumes`, screens
    strictly on non-contrast HU and suppresses any focus with contrast enhancement ΔHU > +25 HU.
    """
    phases = phase_hu_volumes if isinstance(phase_hu_volumes, dict) else {}
    non_contrast_vol = phases.get("non_contrast")
    eval_vol = non_contrast_vol if non_contrast_vol is not None else volume_hu
    enh_vols = {
        k: v
        for k, v in phases.items()
        if k in ("arterial", "portal_venous", "delayed") and v is not None
    }

    dx, dy, dz = float(spacing_mm[0]), float(spacing_mm[1]), float(spacing_mm[2])
    vox_mm3 = dx * dy * dz
    aorta_info = organs.get("aorta") or {}
    aorta_mean = float(aorta_info.get("mean_hu") or 0.0)
    is_contrast_only = (non_contrast_vol is None) and (bool(enh_vols) or aorta_mean >= 85.0)
    if is_contrast_only:
        # Contrast-phase guard: suppress normal enhancing parenchyma/vessels (130-300 HU)
        target_specs = [
            ("pancreas", 300.0, 350.0, True, "pancreatic calcifications (suggestive of chronic calcific pancreatitis)"),
            ("kidney_right", 350.0, 400.0, False, "nephrolithiasis / renal calculus (right kidney)"),
            ("kidney_left", 350.0, 400.0, False, "nephrolithiasis / renal calculus (left kidney)"),
            ("gallbladder", 250.0, 300.0, False, "cholelithiasis / radiodense gallstone"),
            ("liver", 300.0, 350.0, True, "hepatic calcification / granuloma"),
        ]
    else:
        target_specs = [
            ("pancreas", 130.0, 130.0, True, "pancreatic calcifications (suggestive of chronic calcific pancreatitis)"),
            ("kidney_right", 130.0, 150.0, False, "nephrolithiasis / renal calculus (right kidney)"),
            ("kidney_left", 130.0, 150.0, False, "nephrolithiasis / renal calculus (left kidney)"),
            ("gallbladder", 130.0, 130.0, False, "cholelithiasis / radiodense gallstone"),
            ("liver", 130.0, 130.0, True, "hepatic calcification / granuloma"),
        ]
    findings: List[Dict[str, Any]] = []

    for org_name, vox_thresh, peak_thresh, do_erode, clinical_label in target_specs:
        oinfo = organs.get(org_name)
        if not oinfo or not oinfo.get("organ_id"):
            continue
        oid = int(oinfo["organ_id"])
        bbox = oinfo.get("bbox")
        omask = _extract_organ_mask(organ_label_map, oid)
        if do_erode:
            omask = _erode_mask_1vox(omask)

        # Build hyperdense binary mask inside organ on eval_vol (non-contrast preferred)
        try:
            import numpy as np

            vol_arr = np.asarray(eval_vol, dtype=np.float32)
            calc_mask: Any = (np.asarray(omask) > 0) & (vol_arr >= vox_thresh)
            if not calc_mask.any():
                continue
        except ImportError:
            nx = len(omask)
            ny = len(omask[0]) if nx else 0
            nz = len(omask[0][0]) if ny else 0
            calc_mask = [[[0 for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]
            any_hit = False
            for x in range(nx):
                for y in range(ny):
                    for z in range(nz):
                        if float(omask[x][y][z]) > 0.0 and float(eval_vol[x][y][z]) >= vox_thresh:
                            calc_mask[x][y][z] = 1
                            any_hit = True
            if not any_hit:
                continue

        comps = label_connected_components_3d(calc_mask)
        valid_foci: List[Dict[str, Any]] = []
        for comp in comps:
            vol_mm3 = len(comp) * vox_mm3
            if len(comp) < 2 and vol_mm3 < 1.5:
                continue
            if is_contrast_only and vol_mm3 > 8000.0:
                continue
            hu_vals = [_get_val_3d(eval_vol, x, y, z) for x, y, z in comp]
            peak_hu = max(hu_vals)
            mean_eval_hu = sum(hu_vals) / len(hu_vals)
            if peak_hu < peak_thresh:
                continue

            # Contrast-enhancement suppression gate (ΔHU > +25 HU => vascular / excreted contrast)
            if non_contrast_vol is not None and enh_vols:
                nc_mean = sum(_get_val_3d(non_contrast_vol, x, y, z) for x, y, z in comp) / len(comp)
                enh_means = [
                    sum(_get_val_3d(ev, x, y, z) for x, y, z in comp) / len(comp)
                    for ev in enh_vols.values()
                ]
                max_delta = max(em - nc_mean for em in enh_means)
                if max_delta > 25.0:
                    if suppressed_out is not None:
                        suppressed_out.append(
                            {
                                "organ": org_name,
                                "raw_finding": clinical_label,
                                "nc_mean_hu": round(nc_mean, 1),
                                "enhancement_delta_hu": round(max_delta, 1),
                                "status": "suppressed_vascular_or_excreted_contrast",
                                "reason": f"Expected vascular enhancement or excreted collecting-system contrast (ΔHU={max_delta:+.1f} HU > +25 HU).",
                            }
                        )
                    continue

            cx = sum(c[0] for c in comp) / len(comp)
            cy = sum(c[1] for c in comp) / len(comp)
            cz = sum(c[2] for c in comp) / len(comp)
            subreg = (
                compute_subregion_from_bbox(org_name, (cx, cy, cz), tuple(bbox))
                if bbox is not None
                else org_name.replace("_", " ")
            )
            valid_foci.append(
                {
                    "voxel_count": len(comp),
                    "volume_mm3": round(vol_mm3, 2),
                    "peak_hu": round(peak_hu, 1),
                    "mean_hu": round(mean_eval_hu, 1),
                    "slice_index": int(round(cz)),
                    "subregion": subreg,
                }
            )

        if valid_foci:
            valid_foci.sort(key=lambda f: f["volume_mm3"], reverse=True)
            top = valid_foci[0]
            total_mm3 = round(sum(f["volume_mm3"] for f in valid_foci), 1)
            max_peak_hu = round(max(f["peak_hu"] for f in valid_foci), 1)
            findings.append(
                {
                    "detector": "deterministic_hu_calcification",
                    "organ": org_name,
                    "finding_name": clinical_label,
                    "count": len(valid_foci),
                    "total_volume_mm3": total_mm3,
                    "peak_hu": max_peak_hu,
                    "slice_index": top["slice_index"],
                    "subregion": top["subregion"],
                    "anatomical_location": clean_location_phrase(f"within {top['subregion']}"),
                    "foci": valid_foci[:5],
                    "detail": (
                        f"{clinical_label}: {len(valid_foci)} focus/foci in {top['subregion']} "
                        f"(total {total_mm3:.1f} mm³, peak {max_peak_hu:.1f} HU, slice Z={top['slice_index']})."
                    ),
                }
            )
    return findings


def detect_intra_organ_cysts(
    volume_hu: Any,
    organ_label_map: Any,
    spacing_mm: Tuple[float, float, float],
    organs: Dict[str, Dict[str, Any]],
) -> List[Dict[str, Any]]:
    """
    Zero-VRAM deterministic detector for well-circumscribed simple fluid-range cysts
    (`-10..22 HU`, `hu_delta <= -15 HU`, diameter `>= 6 mm`, volume `>= 0.12 cc`) inside
    kidneys, pancreas, and liver (catches small 8–25 mm cysts on plain CT).
    """
    dx, dy, dz = float(spacing_mm[0]), float(spacing_mm[1]), float(spacing_mm[2])
    vox_cc = (dx * dy * dz) / 1000.0
    cyst_findings: List[Dict[str, Any]] = []

    for org_name in ("kidney_left", "kidney_right", "pancreas", "liver"):
        oinfo = organs.get(org_name)
        if not oinfo or not oinfo.get("organ_id") or oinfo.get("mean_hu") is None:
            continue
        oid = int(oinfo["organ_id"])
        bbox = oinfo.get("bbox")
        omask = _extract_organ_mask(organ_label_map, oid)
        eroded = _erode_mask_1vox(omask)

        # Compute normal-tissue baseline HU inside eroded organ (excluding fat < -20 HU)
        try:
            import numpy as np

            vol_arr = np.asarray(volume_hu, dtype=np.float32)
            er_bool = np.asarray(eroded) > 0
            non_fat = er_bool & (vol_arr >= -20.0)
            if int(non_fat.sum()) < 8:
                continue
            # Use upper-half / median parenchyma HU so a large cyst doesn't drag down baseline
            host_parenchyma_hu = float(np.percentile(vol_arr[non_fat], 65.0))
            cand_mask: Any = er_bool & (vol_arr >= -15.0) & (vol_arr <= 25.0) & (vol_arr <= host_parenchyma_hu - 15.0)
            if not cand_mask.any():
                continue
        except ImportError:
            nx = len(eroded)
            ny = len(eroded[0]) if nx else 0
            nz = len(eroded[0][0]) if ny else 0
            nf_vals = [
                float(volume_hu[x][y][z])
                for x in range(nx)
                for y in range(ny)
                for z in range(nz)
                if float(eroded[x][y][z]) > 0.0 and float(volume_hu[x][y][z]) >= -20.0
            ]
            if len(nf_vals) < 8:
                continue
            nf_vals.sort()
            host_parenchyma_hu = _quantile_sorted(nf_vals, 0.65)
            cand_mask = [[[0 for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]
            any_hit = False
            for x in range(nx):
                for y in range(ny):
                    for z in range(nz):
                        if float(eroded[x][y][z]) > 0.0:
                            v = float(volume_hu[x][y][z])
                            if -15.0 <= v <= 25.0 and v <= host_parenchyma_hu - 15.0:
                                cand_mask[x][y][z] = 1
                                any_hit = True
            if not any_hit:
                continue

        comps = label_connected_components_3d(cand_mask)
        for comp in comps:
            vol_cc = len(comp) * vox_cc
            if vol_cc < 0.12:
                continue
            xs = [c[0] for c in comp]
            ys = [c[1] for c in comp]
            zs = [c[2] for c in comp]
            x_mm = (max(xs) - min(xs) + 1) * dx
            y_mm = (max(ys) - min(ys) + 1) * dy
            z_mm = (max(zs) - min(zs) + 1) * dz
            axes = sorted([x_mm, y_mm, z_mm], reverse=True)
            diam_mm = axes[0]
            if diam_mm < 6.0:
                continue
            # Sphericity / compactness guard: exclude thin vessels/ducts/edges
            elongation = axes[0] / max(axes[1], 0.5)
            bbox_vox = max((max(xs) - min(xs) + 1) * (max(ys) - min(ys) + 1) * (max(zs) - min(zs) + 1), 1)
            fill_ratio = len(comp) / float(bbox_vox)
            if elongation > 3.5 or fill_ratio < 0.25:
                continue

            hu_vals = [_get_val_3d(volume_hu, x, y, z) for x, y, z in comp]
            mean_hu = sum(hu_vals) / len(hu_vals)
            hu_delta = mean_hu - host_parenchyma_hu
            if not (-10.0 <= mean_hu <= 22.0 and hu_delta <= -15.0):
                continue

            cx = sum(xs) / len(comp)
            cy = sum(ys) / len(comp)
            cz = sum(zs) / len(comp)
            z_counts: Dict[int, int] = {}
            for z in zs:
                z_counts[z] = z_counts.get(z, 0) + 1
            peak_z = max(z_counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
            subreg = (
                compute_subregion_from_bbox(org_name, (cx, cy, cz), tuple(bbox))
                if bbox is not None
                else org_name.replace("_", " ")
            )

            if "kidney" in org_name:
                label = f"{subreg} simple cortical cyst"
            elif "pancreas" in org_name:
                label = f"{subreg} cystic lesion"
            else:
                label = f"{subreg} simple hepatic cyst"

            cyst_findings.append(
                {
                    "detector": "deterministic_hu_cyst",
                    "organ": org_name,
                    "finding_name": label,
                    "anatomical_location": clean_location_phrase(f"within {subreg}"),
                    "subregion": subreg,
                    "volume_cc": round(vol_cc, 4),
                    "max_3d_diameter_mm": round(diam_mm, 2),
                    "mean_hu": round(mean_hu, 1),
                    "normal_parenchyma_hu": round(host_parenchyma_hu, 1),
                    "hu_delta": round(hu_delta, 1),
                    "slice_index": int(peak_z),
                    "detail": (
                        f"{label}, ~{diam_mm:.1f} mm ({vol_cc:.2f} cc, mean {mean_hu:.1f} HU, "
                        f"Δ{hu_delta:.1f} HU vs parenchyma, slice Z={peak_z})."
                    ),
                }
            )
    cyst_findings.sort(key=lambda c: c["volume_cc"], reverse=True)
    return cyst_findings


def _component_max_3d_diameter_mm(
    coords: Sequence[Tuple[int, int, int]],
    spacing_mm: Tuple[float, float, float],
    axis_longest_mm: float,
) -> float:
    """Compute exact 3D pairwise diameter across extreme/convex-hull vertices, matching lesion_analysis."""
    dx, dy, dz = float(spacing_mm[0]), float(spacing_mm[1]), float(spacing_mm[2])
    try:
        import numpy as np
        from scipy.spatial import ConvexHull
        from scipy.spatial.distance import pdist

        pts = np.asarray(coords, dtype=np.float64) * np.array([dx, dy, dz], dtype=np.float64)
        if len(pts) >= 4:
            try:
                hull = ConvexHull(pts)
                vpts = pts[hull.vertices]
                d = float(pdist(vpts).max()) if len(vpts) >= 2 else float(axis_longest_mm)
            except Exception:
                d = float(pdist(pts[: min(len(pts), 400)]).max()) if len(pts) >= 2 else float(axis_longest_mm)
        elif len(pts) >= 2:
            d = float(pdist(pts).max())
        else:
            d = max(dx, dy, dz)
        return round(max(d, float(axis_longest_mm)), 2)
    except ImportError:
        extremes = set()
        for key_fn in (
            lambda c: c[0], lambda c: -c[0],
            lambda c: c[1], lambda c: -c[1],
            lambda c: c[2], lambda c: -c[2],
            lambda c: c[0] + c[1] + c[2], lambda c: -(c[0] + c[1] + c[2]),
            lambda c: c[0] - c[1] + c[2], lambda c: -c[0] + c[1] - c[2],
            lambda c: c[0] + c[1] - c[2], lambda c: -c[0] - c[1] + c[2],
        ):
            extremes.add(max(coords, key=key_fn))
        ext_list = list(extremes)
        best = 0.0
        for i in range(len(ext_list)):
            a = ext_list[i]
            for j in range(i + 1, len(ext_list)):
                b = ext_list[j]
                d = math.sqrt(
                    ((a[0] - b[0]) * dx) ** 2
                    + ((a[1] - b[1]) * dy) ** 2
                    + ((a[2] - b[2]) * dz) ** 2
                )
                if d > best:
                    best = d
        return round(max(best, float(axis_longest_mm)), 2)


def detect_focal_hypodense_hepatic_masses(
    volume_hu: Any,
    organ_label_map: Any,
    spacing_mm: Tuple[float, float, float],
    organs: Dict[str, Dict[str, Any]],
    detected_phase: Optional[str] = None,
    phase_hu_volumes: Optional[Dict[str, Any]] = None,
    min_volume_cc: float = 0.25,
    min_diameter_mm: float = 8.0,
    max_lesions: int = 5,
) -> List[Dict[str, Any]]:
    """
    Deterministic zero-VRAM screener for solid/necrotic hypodense focal hepatic masses
    (e.g., 25–60 HU hepatic metastases, primary neoplasms, or abscesses on contrast CT):
      - Erode canonical liver mask by 1–2 voxels (avoid capsule, gallbladder fossa, hilar vessels).
      - Compute healthy parenchymal `median_hu` and `iqr_hu`.
      - Detect 26-connected hypodense clusters with `HU <= median_hu - max(25.0, 1.5 * iqr_hu)`
        and component `15.0 <= mean_hu <= median_hu - 20.0` (excluding fat <-20 HU & cysts <15 HU).
      - Suppress thin tubular hepatic/portal vein branches via elongation/compactness filter.
      - Report top `max_lesions` discrete lesions sorted by volume descending.
    """
    liv_info = organs.get("liver")
    if not liv_info or not liv_info.get("organ_id"):
        return []

    eval_vol = volume_hu
    eval_phase = str(detected_phase or "indeterminate")
    if isinstance(phase_hu_volumes, dict) and phase_hu_volumes:
        if phase_hu_volumes.get("portal_venous") is not None:
            eval_vol = phase_hu_volumes["portal_venous"]
            eval_phase = "portal_venous / venous"
        elif phase_hu_volumes.get("arterial") is not None:
            eval_vol = phase_hu_volumes["arterial"]
            eval_phase = "arterial"
        elif phase_hu_volumes.get("delayed") is not None:
            eval_vol = phase_hu_volumes["delayed"]
            eval_phase = "delayed"

    lid = int(liv_info["organ_id"])
    bbox = liv_info.get("bbox")
    omask = _extract_organ_mask(organ_label_map, lid)
    er1 = _erode_mask_1vox(omask)
    er2 = _erode_mask_1vox(er1)

    dx, dy, dz = float(spacing_mm[0]), float(spacing_mm[1]), float(spacing_mm[2])
    vox_cc = (dx * dy * dz) / 1000.0

    # Choose 2-voxel erosion when >= 64 interior voxels survive; otherwise keep 1-voxel erosion
    try:
        import numpy as np

        er2_arr = np.asarray(er2) > 0
        er_bool = er2_arr if int(er2_arr.sum()) >= 64 else (np.asarray(er1) > 0)
        vol_arr = np.asarray(eval_vol, dtype=np.float32)
        non_fat = er_bool & (vol_arr >= -20.0)
        if int(non_fat.sum()) < 16:
            return []
        nf_vals = vol_arr[non_fat]
        p25, p50, p75 = [float(x) for x in np.percentile(nf_vals, [25.0, 50.0, 75.0])]
        parenchymal_median = p50
        iqr_hu = max(0.0, p75 - p25)
        if eval_phase == "non_contrast (plain)" and parenchymal_median < 55.0:
            return []
        voxel_upper_hu = parenchymal_median - max(25.0, 1.5 * iqr_hu)
        cluster_upper_hu = parenchymal_median - 20.0
        if voxel_upper_hu < 15.0 or cluster_upper_hu < 15.0:
            return []
        cand_mask: Any = er_bool & (vol_arr >= 12.0) & (vol_arr <= voxel_upper_hu)
        if not cand_mask.any():
            return []
    except ImportError:
        nx = len(er1)
        ny = len(er1[0]) if nx else 0
        nz = len(er1[0][0]) if ny else 0
        er2_cnt = sum(1 for x in range(nx) for y in range(ny) for z in range(nz) if float(er2[x][y][z]) > 0.0)
        er_use = er2 if er2_cnt >= 64 else er1
        nf_vals_py = [
            float(eval_vol[x][y][z])
            for x in range(nx)
            for y in range(ny)
            for z in range(nz)
            if float(er_use[x][y][z]) > 0.0 and float(eval_vol[x][y][z]) >= -20.0
        ]
        if len(nf_vals_py) < 16:
            return []
        nf_vals_py.sort()
        parenchymal_median = _quantile_sorted(nf_vals_py, 0.50)
        p25 = _quantile_sorted(nf_vals_py, 0.25)
        p75 = _quantile_sorted(nf_vals_py, 0.75)
        iqr_hu = max(0.0, p75 - p25)
        if eval_phase == "non_contrast (plain)" and parenchymal_median < 55.0:
            return []
        voxel_upper_hu = parenchymal_median - max(25.0, 1.5 * iqr_hu)
        cluster_upper_hu = parenchymal_median - 20.0
        if voxel_upper_hu < 15.0 or cluster_upper_hu < 15.0:
            return []
        cand_mask = [[[0 for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]
        any_hit = False
        for x in range(nx):
            for y in range(ny):
                for z in range(nz):
                    if float(er_use[x][y][z]) > 0.0:
                        v = float(eval_vol[x][y][z])
                        if 12.0 <= v <= voxel_upper_hu:
                            cand_mask[x][y][z] = 1
                            any_hit = True
        if not any_hit:
            return []

    comps = label_connected_components_3d(cand_mask)
    valid_masses: List[Dict[str, Any]] = []
    for comp in comps:
        vol_cc = len(comp) * vox_cc
        if vol_cc < float(min_volume_cc):
            continue

        xs = [c[0] for c in comp]
        ys = [c[1] for c in comp]
        zs = [c[2] for c in comp]
        x_mm = (max(xs) - min(xs) + 1) * dx
        y_mm = (max(ys) - min(ys) + 1) * dy
        z_mm = (max(zs) - min(zs) + 1) * dz
        axes = sorted([x_mm, y_mm, z_mm], reverse=True)
        max_3d_mm = _component_max_3d_diameter_mm(comp, spacing_mm, axes[0])
        if max_3d_mm < float(min_diameter_mm):
            continue

        # Suppress thin tubular hepatic / portal vein branches
        elongation = axes[0] / max(axes[1], 0.5)
        bbox_vox = max((max(xs) - min(xs) + 1) * (max(ys) - min(ys) + 1) * (max(zs) - min(zs) + 1), 1)
        fill_ratio = len(comp) / float(bbox_vox)
        if elongation > 3.5 or fill_ratio < 0.25:
            continue

        hu_vals = [_get_val_3d(eval_vol, x, y, z) for x, y, z in comp]
        mean_hu = sum(hu_vals) / len(hu_vals)
        if not (15.0 <= mean_hu <= cluster_upper_hu):
            continue
        var_hu = sum((v - mean_hu) ** 2 for v in hu_vals) / len(hu_vals)
        std_hu = math.sqrt(var_hu)
        hu_delta = mean_hu - parenchymal_median

        cx = sum(xs) / len(comp)
        cy = sum(ys) / len(comp)
        cz = sum(zs) / len(comp)
        z_counts: Dict[int, int] = {}
        for z in zs:
            z_counts[z] = z_counts.get(z, 0) + 1
        peak_z = max(z_counts.items(), key=lambda kv: (kv[1], kv[0]))[0]
        subreg = (
            compute_subregion_from_bbox("liver", (cx, cy, cz), tuple(bbox))
            if bbox is not None
            else "liver parenchyma"
        )

        # Optional multi-phase enhancement breakdown
        multiphase_curve: Optional[Dict[str, Any]] = None
        if isinstance(phase_hu_volumes, dict) and phase_hu_volumes:
            phase_means: Dict[str, Optional[float]] = {}
            for pname in ("non_contrast", "arterial", "portal_venous", "delayed"):
                pvol = phase_hu_volumes.get(pname)
                if pvol is not None:
                    pvals = [_get_val_3d(pvol, x, y, z) for x, y, z in comp]
                    phase_means[f"hu_{pname}"] = round(sum(pvals) / len(pvals), 2)
            if phase_means:
                nc_h = phase_means.get("hu_non_contrast")
                art_h = phase_means.get("hu_arterial")
                pv_h = phase_means.get("hu_portal_venous")
                art_delta = round(art_h - nc_h, 2) if (art_h is not None and nc_h is not None) else None
                ven_delta = round(pv_h - nc_h, 2) if (pv_h is not None and nc_h is not None) else None
                if art_delta is not None and art_delta >= 20.0 and pv_h is not None and pv_h < art_h - 10.0:
                    pat = "arterial_hyperenhancing_with_washout"
                elif ven_delta is not None and ven_delta >= 15.0:
                    pat = "mildly_enhancing_hypovascular_solid"
                else:
                    pat = "hypovascular_solid_mass"
                multiphase_curve = {
                    **phase_means,
                    "arterial_enhancement_delta": art_delta,
                    "venous_enhancement_delta": ven_delta,
                    "enhancement_pattern": pat,
                }

        axis_dims = [round(a, 2) for a in axes]
        valid_masses.append(
            {
                "detector": "deterministic_hu_hepatic_mass",
                "organ": "liver",
                "finding_name": "focal hepatic mass",
                "anatomical_location": clean_location_phrase(f"within {subreg}"),
                "subregion": subreg,
                "volume_cc": round(vol_cc, 4),
                "max_3d_diameter_mm": round(max_3d_mm, 2),
                "axis_dimensions_mm": axis_dims,
                "mean_hu": round(mean_hu, 1),
                "std_hu": round(std_hu, 1),
                "parenchymal_median_hu": round(parenchymal_median, 1),
                "parenchymal_iqr_hu": round(iqr_hu, 1),
                "normal_parenchyma_hu": round(parenchymal_median, 1),
                "hu_delta": round(hu_delta, 1),
                "slice_index": int(peak_z),
                "peak_z": int(peak_z),
                "centroid_voxel": [round(cx, 2), round(cy, 2), round(cz, 2)],
                "bbox_xyz": [int(min(xs)), int(max(xs)), int(min(ys)), int(max(ys)), int(min(zs)), int(max(zs))],
                "multiphase_curve": multiphase_curve,
                "detail": (
                    f"Focal hypodense hepatic mass in {subreg}: {axis_dims[0]:.1f}×{axis_dims[1]:.1f}×{axis_dims[2]:.1f} mm "
                    f"(max 3D {max_3d_mm:.1f} mm, {vol_cc:.2f} cc, mean {mean_hu:.1f} HU, "
                    f"Δ{hu_delta:.1f} HU vs {parenchymal_median:.1f} HU parenchyma, slice Z={peak_z})."
                ),
            }
        )

    valid_masses.sort(key=lambda m: m["volume_cc"], reverse=True)
    top_masses = valid_masses[: max(1, int(max_lesions))]
    for idx, item in enumerate(top_masses, start=1):
        item["lesion_index"] = idx
    return top_masses


def detect_extravesical_peritoneal_fluid(
    volume_hu: Any,
    organ_label_map: Any,
    spacing_mm: Tuple[float, float, float],
    organs: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    """
    Deterministic check for perihepatic / perisplenic free peritoneal fluid (`-10..20 HU`)
    explicitly OUTSIDE the urinary bladder Z-range (`bladder_z_min..bladder_z_max`).
    """
    liv = organs.get("liver")
    spl = organs.get("spleen")
    if not liv and not spl:
        return {"detected": False, "volume_cc": 0.0, "detail": "Liver/spleen not segmented for perihepatic fluid check."}

    bladder = organs.get("urinary_bladder") or {}
    bl_z_min = bladder.get("z_min")
    bl_z_max = bladder.get("z_max")

    try:
        import numpy as np
        from scipy import ndimage

        org_arr = np.asarray(organ_label_map, dtype=np.int32)
        vol_arr = np.asarray(volume_hu, dtype=np.float32)
        peri_seed = np.zeros(org_arr.shape, dtype=bool)
        if liv and liv.get("organ_id"):
            peri_seed |= org_arr == int(liv["organ_id"])
        if spl and spl.get("organ_id"):
            peri_seed |= org_arr == int(spl["organ_id"])
        rim = ndimage.binary_dilation(peri_seed, iterations=4) & (org_arr == 0)
        if bl_z_min is not None and bl_z_max is not None:
            rim[:, :, int(bl_z_min) : int(bl_z_max) + 1] = False
        fluid_mask = rim & (vol_arr >= -5.0) & (vol_arr <= 20.0)
        fluid_mask = ndimage.binary_opening(fluid_mask, iterations=1)
        dx, dy, dz = float(spacing_mm[0]), float(spacing_mm[1]), float(spacing_mm[2])
        vox_cc = (dx * dy * dz) / 1000.0
        lbl, ncomp = ndimage.label(fluid_mask)
        max_pocket_cc = 0.0
        mean_hu = None
        if ncomp > 0:
            counts = ndimage.sum(fluid_mask, lbl, range(1, ncomp + 1))
            max_idx = int(np.argmax(counts)) + 1
            max_pocket_cc = round(float(counts[max_idx - 1]) * vox_cc, 2)
            pocket_vals = vol_arr[lbl == max_idx]
            if pocket_vals.size > 0:
                mean_hu = round(float(pocket_vals.mean()), 1)
        vol_cc = max_pocket_cc
        detected = vol_cc >= 30.0
        return {
            "detected": detected,
            "volume_cc": vol_cc,
            "mean_hu": mean_hu if detected else None,
            "detail": (
                f"Extravesical perihepatic/perisplenic free fluid pocket ~{vol_cc:.1f} cc (mean {mean_hu} HU) detected."
                if detected
                else f"No significant extravesical perihepatic/perisplenic free fluid (largest pocket {vol_cc:.1f} cc < 30.0 cc)."
            ),
        }
    except ImportError:
        return {"detected": False, "volume_cc": 0.0, "detail": "Skipped extravesical fluid check (scipy unavailable)."}


def localize_mask_in_organ_map(
    binary_mask: Any,
    organ_label_map: Optional[Any],
    organ_id_to_name: Optional[Dict[int, str]] = None,
) -> str:
    """
    Determine the anatomical host or adjacent organ by checking 3D overlap against
    MONAI `wholeBody_ct_segmentation`'s multi-organ label map.
    """
    if organ_label_map is None:
        return "anatomical localization unavailable (multi-organ map absent)"

    id_map = organ_id_to_name or DEFAULT_ORGAN_ID_TO_NAME

    try:
        import numpy as np

        mask = np.asarray(binary_mask) > 0
        org = np.asarray(organ_label_map, dtype=np.int32)
        if mask.shape != org.shape or not mask.any():
            return "not localized (empty or mismatched shape)"

        total_vox = int(mask.sum())
        overlapping_ids, counts = np.unique(org[mask], return_counts=True)
        organ_hits = [
            (int(oid), int(cnt)) for oid, cnt in zip(overlapping_ids, counts) if int(oid) > 0
        ]
        if organ_hits:
            organ_hits.sort(key=lambda t: t[1], reverse=True)
            top_id, top_cnt = organ_hits[0]
            pct = round((top_cnt / float(total_vox)) * 100.0, 1)
            name = id_map.get(top_id, f"organ_{top_id}").replace("_", " ")
            return f"within {name} ({pct}% voxel overlap)"

        try:
            from scipy import ndimage

            dilated = ndimage.binary_dilation(mask, iterations=2)
            adj_ids, adj_counts = np.unique(org[dilated], return_counts=True)
            adj_hits = [
                (int(oid), int(cnt)) for oid, cnt in zip(adj_ids, adj_counts) if int(oid) > 0
            ]
            if adj_hits:
                adj_hits.sort(key=lambda t: t[1], reverse=True)
                names = [
                    id_map.get(oid, f"organ_{oid}").replace("_", " ")
                    for oid, _ in adj_hits[:2]
                ]
                return f"adjacent to {' / '.join(names)}"
        except ImportError:
            pass
        return "extraparenchymal / peritoneal or pleural space"
    except ImportError:
        counts_py: Dict[int, int] = {}
        total_py = 0
        for m_x, o_x in zip(binary_mask, organ_label_map):
            for m_y, o_y in zip(m_x, o_x):
                for m_v, o_v in zip(m_y, o_y):
                    if float(m_v) > 0.0:
                        total_py += 1
                        oid = int(o_v)
                        if oid > 0:
                            counts_py[oid] = counts_py.get(oid, 0) + 1
        if total_py == 0:
            return "not localized (empty mask)"
        if counts_py:
            top_id, top_cnt = max(counts_py.items(), key=lambda kv: kv[1])
            pct = round((top_cnt / float(total_py)) * 100.0, 1)
            name = id_map.get(top_id, f"organ_{top_id}").replace("_", " ")
            return f"within {name} ({pct}% voxel overlap)"
        return "extraparenchymal / peritoneal or pleural space"


def evaluate_pathology_plausibility(
    prompt: str,
    volume_hu: Optional[Any],
    binary_mask: Any,
    spacing_mm: Tuple[float, float, float],
    mean_probability_pct: Optional[float] = None,
    prob_threshold: float = 0.55,
    min_lesion_cc: float = 0.15,
    organ_label_map: Optional[Any] = None,
    organ_id_to_name: Optional[Dict[int, str]] = None,
    measurement_dict: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Apply deterministic CT HU density, probability, and volume plausibility checks
    to a segmented pathology candidate.
    """
    norm_prompt, rule = _lookup_hu_rule(prompt)
    hu_stats = (
        compute_hu_statistics(volume_hu, binary_mask)
        if volume_hu is not None
        else {
            "voxel_count": int((measurement_dict or {}).get("voxel_count", 0)),
            "mean_hu": None,
            "median_hu": None,
            "std_hu": None,
            "p10_hu": None,
            "p25_hu": None,
            "p75_hu": None,
            "p90_hu": None,
            "iqr_hu": None,
        }
    )

    if isinstance(measurement_dict, dict) and measurement_dict:
        vox = int(measurement_dict.get("voxel_count", hu_stats.get("voxel_count") or 0))
        vol_cc = float(measurement_dict.get("volume_cc", 0.0))
        max_3d_mm = float(measurement_dict.get("max_diameter_mm", 0.0))
        max_ax_mm = float(measurement_dict.get("max_axial_diameter_mm", 0.0))
        cent = measurement_dict.get("centroid_voxel")
        centroid_z = round(float(cent[2]), 2) if isinstance(cent, (list, tuple)) and len(cent) >= 3 else None
        if mean_probability_pct is None:
            mean_probability_pct = measurement_dict.get("mean_probability_pct")
    else:
        try:
            import numpy as np

            coords_arr = np.argwhere(np.asarray(binary_mask) > 0)
            coords = [(int(r[0]), int(r[1]), int(r[2])) for r in coords_arr]
        except ImportError:
            _, coords = _iter_masked_coords_and_values(binary_mask, binary_mask)
        geom = _compute_geometry_from_coords(coords, spacing_mm)
        vox = geom["voxel_count"]
        vol_cc = geom["volume_cc"]
        max_3d_mm = geom["max_3d_diameter_mm"]
        max_ax_mm = geom["max_axial_diameter_mm"]
        centroid_z = geom["centroid_z"]

    reasons: List[str] = []
    if vox == 0:
        reasons.append("empty segmentation mask (0 voxels)")
    elif vol_cc < float(min_lesion_cc):
        reasons.append(f"volume {vol_cc:.4f} cc < min_lesion_cc {min_lesion_cc:.2f} cc")

    if mean_probability_pct is not None and vox > 0:
        min_prob_pct = float(prob_threshold) * 100.0
        if float(mean_probability_pct) < min_prob_pct:
            reasons.append(
                f"mean probability {float(mean_probability_pct):.2f}% < threshold {min_prob_pct:.1f}%"
            )

    mean_hu = hu_stats.get("mean_hu")
    p90_hu = hu_stats.get("p90_hu")
    if vox > 0 and mean_hu is not None:
        if "min_mean_hu" in rule and float(mean_hu) < float(rule["min_mean_hu"]):
            reasons.append(
                f"mean CT density {float(mean_hu):.1f} HU < expected min {rule['min_mean_hu']:.1f} HU for '{norm_prompt}'"
            )
        if "max_mean_hu" in rule and float(mean_hu) > float(rule["max_mean_hu"]):
            reasons.append(
                f"mean CT density {float(mean_hu):.1f} HU > expected max {rule['max_mean_hu']:.1f} HU for '{norm_prompt}'"
            )
        if "min_p90_hu" in rule:
            p90_val = float(p90_hu if p90_hu is not None else mean_hu)
            if p90_val < float(rule["min_p90_hu"]) and float(mean_hu) < float(rule["min_p90_hu"]):
                reasons.append(
                    f"calcification/stone density too low (mean={float(mean_hu):.1f} HU, p90={p90_val:.1f} HU < {rule['min_p90_hu']:.1f} HU)"
                )

    plausible = len(reasons) == 0 and vox > 0
    location = (
        clean_location_phrase(localize_mask_in_organ_map(binary_mask, organ_label_map, organ_id_to_name))
        if vox > 0
        else "not detected"
    )

    return {
        "prompt": prompt.strip(),
        "finding_name": prompt.strip(),
        "category": rule.get("category", "general"),
        "status": "CONFIRMED_PLAUSIBLE" if plausible else "REJECTED_LOW_PLAUSIBILITY",
        "plausible": plausible,
        "rejection_reasons": reasons,
        "anatomical_location": location,
        "voxel_count": vox,
        "volume_cc": round(vol_cc, 4),
        "max_3d_diameter_mm": round(max_3d_mm, 2),
        "max_axial_diameter_mm": round(max_ax_mm, 2),
        "centroid_z": centroid_z,
        "slice_index": int(round(centroid_z)) if centroid_z is not None else None,
        "mean_probability_pct": round(float(mean_probability_pct), 2) if mean_probability_pct is not None else None,
        "mean_hu": mean_hu,
        "median_hu": hu_stats.get("median_hu"),
        "std_hu": hu_stats.get("std_hu"),
        "p10_hu": hu_stats.get("p10_hu"),
        "p90_hu": p90_hu,
        "hu_stats": hu_stats,
    }


def extract_multi_organ_biomarker_panel(
    volume_hu: Optional[Any],
    organ_label_map: Optional[Any],
    spacing_mm: Tuple[float, float, float],
    organ_id_to_name: Optional[Dict[int, str]] = None,
    series_description: Optional[str] = None,
    study_description: Optional[str] = None,
    region: str = "abdomen",
    phase_hu_volumes: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Quantify volume, max 3D diameter, craniocaudal extent, z-bounds, and HU distribution
    for every organ present in `organ_label_map`, plus zero-VRAM detectors:
      - Auto contrast phase
      - Intra-organ calcifications/calculi (>= 130 HU)
      - Intra-organ simple cysts (-10..22 HU)
      - Steatosis, hepatomegaly/splenomegaly, pancreatic atrophy, urinary bladder bounds,
        bone sclerotic foci (> 600 HU), lung/chest screen, and extravesical fluid check.
    """
    if volume_hu is None or organ_label_map is None:
        return {
            "status": "UNAVAILABLE",
            "reason": "Raw HU volume or MONAI multi-organ label map unavailable.",
            "detected_contrast_phase": "indeterminate",
            "organs": {},
            "diffuse_disease_flags": [],
            "calcification_findings": [],
            "cyst_findings": [],
            "hepatic_mass_findings": [],
            "urinary_bladder_context": None,
            "extravesical_peritoneal_fluid": {"detected": False, "volume_cc": 0.0},
            "chest_screen_flags": [],
            "bone_screen_flags": [],
        }

    id_map = organ_id_to_name or DEFAULT_ORGAN_ID_TO_NAME
    organs: Dict[str, Dict[str, Any]] = {}

    try:
        import numpy as np

        vol = np.asarray(volume_hu, dtype=np.float32)
        org = np.asarray(organ_label_map, dtype=np.int32)
        if vol.shape != org.shape:
            raise ValueError(f"HU volume shape {vol.shape} != organ label map shape {org.shape}.")

        dx, dy, dz = float(spacing_mm[0]), float(spacing_mm[1]), float(spacing_mm[2])
        spacing_vec = np.array([dx, dy, dz], dtype=np.float64)
        for oid in sorted(int(x) for x in np.unique(org) if int(x) > 0):
            mask = org == oid
            vox = int(mask.sum())
            if vox < 10:
                continue
            organ_name = id_map.get(oid, f"organ_{oid}")
            hu_stats = compute_hu_statistics(vol, mask)
            coords = np.argwhere(mask)
            mins = coords.min(axis=0)
            maxs = coords.max(axis=0)
            span_mm = (maxs - mins + 1) * spacing_vec
            max_3d = float(np.linalg.norm(span_mm))
            try:
                from scipy import ndimage
                from pipeline.segment_measure import _exact_max_pairwise_distance

                eroded_org = ndimage.binary_erosion(mask, border_value=0)
                surface_org = mask ^ eroded_org
                surf_pts = np.argwhere(surface_org)
                if surf_pts.shape[0] == 0:
                    surf_pts = coords
                max_3d = float(_exact_max_pairwise_distance(surf_pts.astype(np.float64) * spacing_vec))
            except Exception:
                pass
            max_3d = round(max_3d, 2)
            cc_mm = round(float(span_mm[2]), 2)
            vol_cc = round((vox * dx * dy * dz) / 1000.0, 4)
            organs[organ_name] = {
                "organ_id": oid,
                "voxel_count": vox,
                "volume_cc": vol_cc,
                "max_3d_diameter_mm": max_3d,
                "craniocaudal_mm": cc_mm,
                "z_min": int(mins[2]),
                "z_max": int(maxs[2]),
                "bbox": [int(mins[0]), int(maxs[0]), int(mins[1]), int(maxs[1]), int(mins[2]), int(maxs[2])],
                "mean_hu": hu_stats["mean_hu"],
                "median_hu": hu_stats["median_hu"],
                "iqr_hu": hu_stats["iqr_hu"],
                "p10_hu": hu_stats["p10_hu"],
                "p90_hu": hu_stats["p90_hu"],
                "high_attenuation_gt180_voxels": hu_stats["high_attenuation_gt180_voxels"],
            }
    except ImportError:
        present_ids = set()
        for o_x in organ_label_map:
            for o_y in o_x:
                for val in o_y:
                    if int(val) > 0:
                        present_ids.add(int(val))
        for oid in sorted(present_ids):
            mask_py = [
                [[1 if int(val) == oid else 0 for val in o_y] for o_y in o_x]
                for o_x in organ_label_map
            ]
            hu_stats = compute_hu_statistics(volume_hu, mask_py)
            vox = int(hu_stats["voxel_count"] or 0)
            if vox == 0:
                continue
            _, coords = _iter_masked_coords_and_values(volume_hu, mask_py)
            geom = _compute_geometry_from_coords(coords, spacing_mm)
            bbox = geom["bbox"]
            organ_name = id_map.get(oid, f"organ_{oid}")
            organs[organ_name] = {
                "organ_id": oid,
                "voxel_count": vox,
                "volume_cc": geom["volume_cc"],
                "max_3d_diameter_mm": geom["max_3d_diameter_mm"],
                "craniocaudal_mm": geom["craniocaudal_mm"],
                "z_min": int(bbox[4]) if bbox else None,
                "z_max": int(bbox[5]) if bbox else None,
                "bbox": list(bbox) if bbox else None,
                "mean_hu": hu_stats["mean_hu"],
                "median_hu": hu_stats["median_hu"],
                "iqr_hu": hu_stats["iqr_hu"],
                "p10_hu": hu_stats["p10_hu"],
                "p90_hu": hu_stats["p90_hu"],
                "high_attenuation_gt180_voxels": hu_stats["high_attenuation_gt180_voxels"],
            }

    phase_info = estimate_ct_contrast_phase(
        organs=organs,
        series_description=series_description,
        study_description=study_description,
    )
    detected_phase = phase_info["detected_contrast_phase"]

    suppressed_contrast_foci: List[Dict[str, Any]] = []
    calc_findings = detect_intra_organ_calcifications(
        volume_hu,
        organ_label_map,
        spacing_mm,
        organs,
        phase_hu_volumes=phase_hu_volumes,
        suppressed_out=suppressed_contrast_foci,
    )
    cyst_findings = detect_intra_organ_cysts(volume_hu, organ_label_map, spacing_mm, organs)
    hepatic_mass_findings = detect_focal_hypodense_hepatic_masses(
        volume_hu,
        organ_label_map,
        spacing_mm,
        organs,
        detected_phase=detected_phase,
        phase_hu_volumes=phase_hu_volumes,
    )
    extravesical_fluid = detect_extravesical_peritoneal_fluid(volume_hu, organ_label_map, spacing_mm, organs)

    flags: List[Dict[str, Any]] = []
    liver = organs.get("liver")
    spleen = organs.get("spleen")
    pancreas = organs.get("pancreas")

    # 1. Hepatic steatosis screen
    if liver and liver.get("mean_hu") is not None:
        liv_hu = float(liver["mean_hu"])
        sp_hu = float(spleen["mean_hu"]) if (spleen and spleen.get("mean_hu") is not None) else None
        liv_minus_sp = round(liv_hu - sp_hu, 1) if sp_hu is not None else None
        is_plain_or_unknown = detected_phase in ("non_contrast (plain)", "indeterminate")
        if (is_plain_or_unknown and liv_hu < 40.0) or (liv_minus_sp is not None and liv_minus_sp < -10.0):
            flags.append(
                {
                    "flag_type": "HEPATIC_STEATOSIS_SCREEN",
                    "severity": "MODERATE",
                    "organ": "liver",
                    "detail": (
                        f"Possible hepatic steatosis: liver mean {liv_hu:.1f} HU"
                        + (f", liver-minus-spleen delta {liv_minus_sp:.1f} HU" if liv_minus_sp is not None else "")
                        + f" (estimated phase: {detected_phase})."
                    ),
                }
            )

    # 2. Hepatomegaly / Splenomegaly
    if liver and (float(liver.get("volume_cc", 0.0)) > 2000.0 or (float(liver.get("volume_cc", 0.0)) > 1650.0 and float(liver.get("craniocaudal_mm", 0.0)) > 175.0)):
        flags.append(
            {
                "flag_type": "POSSIBLE_HEPATOMEGALY",
                "severity": "LOW_MEDIUM",
                "organ": "liver",
                "detail": (
                    f"Liver volume {float(liver['volume_cc']):.1f} cc "
                    f"(craniocaudal span {float(liver.get('craniocaudal_mm', 0.0)):.1f} mm) exceeds screening threshold "
                    "(>2000 cc or >160 mm; correlate with body habitus)."
                ),
            }
        )
    if spleen and (float(spleen.get("volume_cc", 0.0)) > 350.0 or float(spleen.get("max_3d_diameter_mm", 0.0)) > 130.0):
        flags.append(
            {
                "flag_type": "POSSIBLE_SPLENOMEGALY",
                "severity": "LOW_MEDIUM",
                "organ": "spleen",
                "detail": (
                    f"Spleen volume {float(spleen['volume_cc']):.1f} cc "
                    f"(max diameter {float(spleen.get('max_3d_diameter_mm', 0.0)):.1f} mm) exceeds screening threshold "
                    "(>350 cc or >130 mm; correlate with body habitus)."
                ),
            }
        )

    # 3. Pancreatic atrophy & calcific pancreatitis flag
    has_panc_calc = any(cf.get("organ") == "pancreas" for cf in calc_findings)
    if pancreas and float(pancreas.get("volume_cc", 0.0)) < 45.0:
        flags.append(
            {
                "flag_type": "PANCREATIC_ATROPHY_SCREEN",
                "severity": "MODERATE" if has_panc_calc else "LOW_MEDIUM",
                "organ": "pancreas",
                "detail": (
                    f"Reduced pancreatic volume ({float(pancreas['volume_cc']):.1f} cc < 45.0 cc)"
                    + (" with concurrent parenchymal/ductal calcifications (chronic calcific pancreatitis pattern)." if has_panc_calc else " (possible pancreatic atrophy; verify age/habitus).")
                ),
            }
        )

    # 4. Surface calcification & high-attenuation flags cleanly
    for cf in calc_findings:
        flags.append(
            {
                "flag_type": "CALCIFICATION_OR_CALCULUS_SCREEN",
                "severity": "MODERATE",
                "organ": cf["organ"],
                "detail": cf["detail"],
            }
        )

    # Keep backwards-compatible HIGH_ATTENUATION_FOCI_SCREEN strictly on non-contrast HU when present
    non_contrast_vol = (
        phase_hu_volumes.get("non_contrast")
        if isinstance(phase_hu_volumes, dict)
        else None
    )
    eval_calc_vol = non_contrast_vol if non_contrast_vol is not None else volume_hu
    is_plain_phase = (
        (non_contrast_vol is not None)
        or ("non_contrast" in str(detected_phase).lower())
        or ("plain" in str(detected_phase).lower())
    )
    for calc_organ in (("gallbladder", "kidney_right", "kidney_left") if is_plain_phase else ()):
        org_info = organs.get(calc_organ)
        if not org_info or not org_info.get("organ_id"):
            continue
        if non_contrast_vol is not None:
            nc_stats = compute_hu_statistics(eval_calc_vol, _extract_organ_mask(organ_label_map, int(org_info["organ_id"])))
            hi_vox = int(nc_stats.get("high_attenuation_gt180_voxels") or 0)
            p90_disp = nc_stats.get("p90_hu")
        else:
            hi_vox = int(org_info.get("high_attenuation_gt180_voxels") or 0)
            p90_disp = org_info.get("p90_hu")
        if hi_vox >= 3:
            flags.append(
                {
                    "flag_type": "HIGH_ATTENUATION_FOCI_SCREEN",
                    "severity": "MODERATE",
                    "organ": calc_organ,
                    "detail": (
                        f"Detected {hi_vox} voxels > 180 HU inside {calc_organ.replace('_', ' ')} "
                        f"(p90={p90_disp} HU); possible calculus/calcification."
                    ),
                }
            )

    # 5. Urinary bladder distension & Z-range context (used to prevent ascites hallucination!)
    bladder_ctx: Optional[Dict[str, Any]] = None
    bladder = organs.get("urinary_bladder")
    if bladder:
        bl_calc = int(bladder.get("high_attenuation_gt180_voxels") or 0) >= 3
        bladder_ctx = {
            "volume_cc": round(float(bladder["volume_cc"]), 1),
            "mean_hu": bladder.get("mean_hu"),
            "bladder_z_min": bladder.get("z_min"),
            "bladder_z_max": bladder.get("z_max"),
            "distended": float(bladder["volume_cc"]) >= 250.0,
            "hyperdense_focus_or_calculus_flag": bl_calc,
        }

    # 6. Bone sclerotic focus screen (> 600 HU inside medullary spine/sacrum)
    bone_flags: List[Dict[str, Any]] = []
    for bone_name in ("spine", "sacrum"):
        binfo = organs.get(bone_name)
        if not binfo or not binfo.get("organ_id"):
            continue
        try:
            import numpy as np

            bmask = _erode_mask_1vox(_extract_organ_mask(organ_label_map, int(binfo["organ_id"])))
            vol_arr = np.asarray(volume_hu, dtype=np.float32)
            scl = (np.asarray(bmask) > 0) & (vol_arr > 600.0)
            if int(scl.sum()) >= 3:
                comps = label_connected_components_3d(scl)
                valid_scl = [c for c in comps if len(c) >= 3]
                if valid_scl:
                    top_c = max(valid_scl, key=len)
                    peak_z = int(round(sum(c[2] for c in top_c) / len(top_c)))
                    peak_hu = round(max(float(vol_arr[x, y, z]) for x, y, z in top_c), 1)
                    bone_flags.append(
                        {
                            "flag_type": "BONE_SCLEROTIC_FOCUS_SCREEN",
                            "organ": bone_name,
                            "count": len(valid_scl),
                            "peak_hu": peak_hu,
                            "slice_index": peak_z,
                            "detail": (
                                f"Intra-osseous hyperdense sclerotic focus in {bone_name} "
                                f"({len(valid_scl)} cluster(s), peak {peak_hu:.1f} HU, slice Z={peak_z}; "
                                "enostosis/bone island vs. sclerotic metastasis)."
                            ),
                        }
                    )
        except ImportError:
            pass

    # 7. Lung / Chest screen (when total lung volume > 300 cc or chest region)
    chest_flags: List[Dict[str, Any]] = []
    lung_r = organs.get("lung_right")
    lung_l = organs.get("lung_left")
    total_lung_cc = float((lung_r or {}).get("volume_cc", 0.0)) + float((lung_l or {}).get("volume_cc", 0.0))
    if total_lung_cc > 300.0 or region.strip().lower() in ("chest", "chest_abdomen", "whole_body"):
        try:
            import numpy as np
            from scipy import ndimage

            vol_arr = np.asarray(volume_hu, dtype=np.float32)
            org_arr = np.asarray(organ_label_map, dtype=np.int32)
            dx, dy, dz = float(spacing_mm[0]), float(spacing_mm[1]), float(spacing_mm[2])
            vox_cc = (dx * dy * dz) / 1000.0

            for lname, linfo in (("lung_right", lung_r), ("lung_left", lung_l)):
                if not linfo or not linfo.get("organ_id"):
                    continue
                lmask = org_arr == int(linfo["organ_id"])
                er_lung = _erode_mask_1vox(lmask)
                if is_plain_phase:
                    dense = (np.asarray(er_lung) > 0) & (vol_arr > -300.0)
                else:
                    # Exclude contrast-opacified pulmonary vessels (>100 HU) and thin tubular branches
                    dense = (np.asarray(er_lung) > 0) & (vol_arr > -300.0) & (vol_arr < 100.0)
                dense = ndimage.binary_opening(dense, iterations=1)
                if int(dense.sum()) * vox_cc >= 0.50:
                    comps = [c for c in label_connected_components_3d(dense) if len(c) * vox_cc >= 0.50]
                    if comps:
                        comps.sort(key=len, reverse=True)
                        top_c = comps[0]
                        top_vol = round(len(top_c) * vox_cc, 2)
                        peak_z = int(round(sum(c[2] for c in top_c) / len(top_c)))
                        chest_flags.append(
                            {
                                "flag_type": "PULMONARY_DENSITY_SCREEN",
                                "organ": lname,
                                "count": len(comps),
                                "largest_volume_cc": top_vol,
                                "slice_index": peak_z,
                                "detail": (
                                    f"Pulmonary opacity/nodule in {lname.replace('_', ' ')} "
                                    f"({len(comps)} compact focus/foci, largest {top_vol:.1f} cc, slice Z={peak_z})."
                                ),
                            }
                        )
                # Dependent pleural fluid check (-5..25 HU contiguous pocket >= 75 cc outside lung)
                pleural_rim = ndimage.binary_dilation(lmask, iterations=4) & (org_arr == 0)
                p_fluid = pleural_rim & (vol_arr >= -5.0) & (vol_arr <= 25.0)
                p_fluid = ndimage.binary_opening(p_fluid, iterations=1)
                plbl, pncomp = ndimage.label(p_fluid)
                pf_cc = 0.0
                if pncomp > 0:
                    pcounts = ndimage.sum(p_fluid, plbl, range(1, pncomp + 1))
                    pf_cc = round(float(max(pcounts)) * vox_cc, 1)
                if pf_cc >= 75.0:
                    chest_flags.append(
                        {
                            "flag_type": "PLEURAL_FLUID_SCREEN",
                            "organ": lname,
                            "volume_cc": pf_cc,
                            "detail": f"Dependent pleural-space fluid-range density adjacent to {lname.replace('_', ' ')} (~{pf_cc:.1f} cc).",
                        }
                    )
        except ImportError:
            pass

    return {
        "status": "COMPLETED" if organs else "NO_ORGANS_DETECTED",
        "organ_count": len(organs),
        "detected_contrast_phase": detected_phase,
        "contrast_phase_detail": phase_info,
        "organs": organs,
        "diffuse_disease_flags": flags,
        "calcification_findings": calc_findings,
        "suppressed_contrast_foci": suppressed_contrast_foci,
        "cyst_findings": cyst_findings,
        "hepatic_mass_findings": hepatic_mass_findings,
        "urinary_bladder_context": bladder_ctx,
        "extravesical_peritoneal_fluid": extravesical_fluid,
        "bone_screen_flags": bone_flags,
        "chest_screen_flags": chest_flags,
    }
