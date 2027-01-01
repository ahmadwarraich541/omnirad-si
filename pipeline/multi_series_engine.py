"""
Full-Volume & Multi-Series 3D CT Study Engine (`pipeline/multi_series_engine.py`, v3.0).

Capabilities:
  1. Automatic Study & Series Triage (`scan_study_directory`, `triage_study_series`):
     Filters out Topograms, Dose Reports, Patient Protocols, MPR ranges (< 30 slices),
     and Coronal/Sagittal reformats when full 3D axial volumes exist.
  2. Contrast Phase Auto-Classification (`classify_series_contrast_phase`):
     Combines DICOM metadata (`SeriesDescription`, `ContrastBolusAgent`, `AcquisitionTime`)
     with deterministic aortic / IVC HU attenuation thresholds:
       - `non_contrast`: aorta_hu < 65
       - `arterial`: aorta_hu >= 180
       - `portal_venous`: 85 <= aorta_hu < 180
       - `delayed`: delayed metadata/timing or 65 <= aorta_hu < 85 with contrast administered
  3. Primary Reference Selection & Safe Resampling (`select_primary_reference_series`,
     `resample_volume_preserving_hu`):
     Selects portal_venous 1.5–2.5 mm axial when present; safely downsamples ultra-thin
     (< 1.0 mm, e.g., 1,001-slice) volumes preserving exact HU scale.
  4. Multi-Phase Co-Registration & Enhancement Maps (`coregister_phase_to_reference`,
     `compute_multiphase_enhancement_curve`):
     Co-registers secondary phases via SimpleITK Mattes Mutual Information rigid/affine
     registration (falling back cleanly to physical-space resampling if registration diverges)
     and computes `hu_non_contrast`, `hu_arterial`, `hu_portal_venous`, `hu_delayed`,
     `arterial_enhancement_delta`, and `venous_washout_flag`.
"""

from __future__ import annotations

import gc
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple


NON_DIAGNOSTIC_KEYWORDS = (
    "topogram",
    "scout",
    "localizer",
    "dose report",
    "dose_info",
    "dose info",
    "patient protocol",
    "protocol",
    "save screen",
    "screensave",
    "summary",
)

REFORMAT_KEYWORDS = ("coronal", "sagittal", "mip", "mpr", "minip", "3d vrr")


@dataclass(frozen=True)
class SeriesTriageItem:
    """Metadata and triage classification for a single CT series inside a study."""

    series_uid: str
    series_path: str
    modality: str
    series_description: str
    slice_count: int
    slice_thickness_mm: Optional[float]
    plane: str  # "axial", "coronal", "sagittal", "unknown"
    kept: bool
    exclusion_reason: Optional[str] = None
    contrast_phase: str = "indeterminate"
    contrast_phase_confidence: str = "LOW"
    contrast_bolus_agent: Optional[str] = None
    acquisition_time: Optional[str] = None
    aorta_hu: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _infer_plane_from_orientation(
    orientation: Optional[Sequence[float]],
    series_description: str = "",
) -> str:
    if orientation and len(orientation) >= 6:
        try:
            r = [float(x) for x in orientation[:3]]
            c = [float(x) for x in orientation[3:6]]
            # Cross product gives slice normal vector (nx, ny, nz)
            nx = abs(r[1] * c[2] - r[2] * c[1])
            ny = abs(r[2] * c[0] - r[0] * c[2])
            nz = abs(r[0] * c[1] - r[1] * c[0])
            if nz >= max(nx, ny) and nz >= 0.6:
                return "axial"
            if ny >= max(nx, nz) and ny >= 0.6:
                return "coronal"
            if nx >= max(ny, nz) and nx >= 0.6:
                return "sagittal"
        except Exception:
            pass
    desc = f" {str(series_description or '').lower()} "
    if " cor " in desc or desc.strip().startswith("cor") or "coronal" in desc:
        return "coronal"
    if " sag " in desc or desc.strip().startswith("sag") or "sagittal" in desc:
        return "sagittal"
    return "axial"


def classify_series_contrast_phase(
    series_description: Optional[str] = None,
    contrast_bolus_agent: Optional[str] = None,
    acquisition_time_sec: Optional[float] = None,
    baseline_time_sec: Optional[float] = None,
    aorta_hu: Optional[float] = None,
    ivc_hu: Optional[float] = None,
    portal_vein_hu: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Classify CT series contrast phase using deterministic aortic/IVC HU thresholds
    corroborated by DICOM tags (`SeriesDescription`, `ContrastBolusAgent`, timing).
    """
    desc = str(series_description or "").strip().lower()
    agent = str(contrast_bolus_agent or "").strip()
    has_agent = bool(agent) and agent.lower() not in {"none", "na", "no", "null"}

    rel_sec: Optional[float] = None
    if acquisition_time_sec is not None and baseline_time_sec is not None:
        rel_sec = float(acquisition_time_sec) - float(baseline_time_sec)

    # 1. Primary objective vascular attenuation classification
    if aorta_hu is not None:
        ahu = float(aorta_hu)
        if ahu >= 180.0:
            return {
                "phase": "arterial",
                "confidence": "HIGH",
                "evidence": f"Aortic lumen mean {ahu:.1f} HU (>= 180 HU arterial peak).",
            }
        if 85.0 <= ahu < 180.0:
            if any(k in desc for k in ("delay", "equilib", "3min", "5min", "180s", "washout")) or (rel_sec is not None and rel_sec >= 150.0):
                return {
                    "phase": "delayed",
                    "confidence": "HIGH",
                    "evidence": f"Aortic HU {ahu:.1f} with delayed timing/description.",
                }
            if (
                (ahu >= 145.0 and portal_vein_hu is not None and (ahu - float(portal_vein_hu)) >= 40.0)
                or (ahu >= 150.0 and rel_sec is not None and rel_sec <= 15.0 and has_agent)
            ):
                return {
                    "phase": "arterial",
                    "confidence": "MEDIUM_HIGH",
                    "evidence": f"Aortic lumen mean {ahu:.1f} HU with arterial-to-portal gradient / early acquisition timing.",
                }
            return {
                "phase": "portal_venous",
                "confidence": "HIGH",
                "evidence": (
                    f"Aortic lumen mean {ahu:.1f} HU (85–180 HU venous range)"
                    + (f", portal vein {float(portal_vein_hu):.1f} HU." if portal_vein_hu is not None else ".")
                ),
            }
        if ahu < 65.0:
            if any(k in desc for k in ("delay", "urogram", "excretory", "10min")) or (rel_sec is not None and rel_sec >= 180.0 and has_agent):
                return {
                    "phase": "delayed",
                    "confidence": "MEDIUM",
                    "evidence": f"Aortic HU {ahu:.1f} with explicit delayed/excretory indicators.",
                }
            return {
                "phase": "non_contrast",
                "confidence": "HIGH",
                "evidence": f"Aortic lumen mean {ahu:.1f} HU (< 65 HU unenhanced baseline).",
            }
        # 65 <= aorta_hu < 85 borderline window
        if any(k in desc for k in ("delay", "equilib", "late")) or (rel_sec is not None and rel_sec >= 150.0):
            return {
                "phase": "delayed",
                "confidence": "MEDIUM",
                "evidence": f"Aortic HU {ahu:.1f} (65–85 HU) with delayed timing/tag.",
            }
        if portal_vein_hu is not None and float(portal_vein_hu) >= 85.0:
            return {
                "phase": "portal_venous",
                "confidence": "MEDIUM",
                "evidence": f"Borderline aorta {ahu:.1f} HU but portal vein {float(portal_vein_hu):.1f} HU >= 85 HU.",
            }
        if ivc_hu is not None and float(ivc_hu) >= 85.0:
            return {
                "phase": "portal_venous",
                "confidence": "MEDIUM",
                "evidence": f"IVC lumen {float(ivc_hu):.1f} HU >= 85 HU.",
            }
        if has_agent:
            return {
                "phase": "delayed",
                "confidence": "LOW",
                "evidence": f"Contrast agent recorded ('{agent}') with equilibrated aorta HU {ahu:.1f}.",
            }
        return {
            "phase": "non_contrast",
            "confidence": "LOW",
            "evidence": f"Aortic HU {ahu:.1f} without contrast bolus agent.",
        }

    # 2. Metadata-only fallback when voxel HU has not been sampled yet
    if any(k in desc for k in ("plain", "non-con", "noncon", "unenh", "pre", "ncct", "without")):
        return {
            "phase": "non_contrast",
            "confidence": "MEDIUM",
            "evidence": f"SeriesDescription '{series_description}' indicates unenhanced CT.",
        }
    if any(k in desc for k in ("art", "cta", "angio", "bolus")):
        return {
            "phase": "arterial",
            "confidence": "MEDIUM",
            "evidence": f"SeriesDescription '{series_description}' indicates arterial phase.",
        }
    if any(k in desc for k in ("pv", "portal", "venous", "portovenous", "c+", "cect", "contrast")):
        return {
            "phase": "portal_venous",
            "confidence": "MEDIUM",
            "evidence": f"SeriesDescription '{series_description}' indicates portal venous/contrast phase.",
        }
    if any(k in desc for k in ("delay", "equilib", "late", "washout")):
        return {
            "phase": "delayed",
            "confidence": "MEDIUM",
            "evidence": f"SeriesDescription '{series_description}' indicates delayed phase.",
        }
    if has_agent:
        return {
            "phase": "portal_venous",
            "confidence": "LOW",
            "evidence": f"ContrastBolusAgent '{agent}' present; defaulting pending HU verification.",
        }
    return {
        "phase": "non_contrast",
        "confidence": "LOW",
        "evidence": "No contrast agent or arterial/venous description detected.",
    }


def triage_study_series(
    series_descriptors: Sequence[Dict[str, Any]],
    min_diagnostic_slices: int = 30,
) -> Dict[str, Any]:
    """
    Filter raw study series descriptors into diagnostic full-volume axial series vs.
    excluded non-diagnostic scouts/dose reports/MPR reformats.
    """
    preliminary: List[SeriesTriageItem] = []
    for idx, raw in enumerate(series_descriptors, start=1):
        uid = str(raw.get("series_uid") or raw.get("SeriesInstanceUID") or f"series_{idx:02d}")
        spath = str(raw.get("series_path") or raw.get("path") or "")
        modality = str(raw.get("modality") or raw.get("Modality") or "CT").strip().upper()
        desc = str(raw.get("series_description") or raw.get("SeriesDescription") or "").strip()
        image_type = str(raw.get("image_type") or raw.get("ImageType") or "").lower()
        slice_count = int(raw.get("slice_count") or raw.get("num_instances") or 0)
        thickness = raw.get("slice_thickness_mm") or raw.get("SliceThickness")
        thickness_f = float(thickness) if thickness is not None else None
        plane = _infer_plane_from_orientation(raw.get("image_orientation_patient"), desc)

        phase_info = classify_series_contrast_phase(
            series_description=desc,
            contrast_bolus_agent=raw.get("contrast_bolus_agent") or raw.get("ContrastBolusAgent"),
            acquisition_time_sec=raw.get("acquisition_time_sec"),
            baseline_time_sec=raw.get("baseline_time_sec"),
            aorta_hu=raw.get("aorta_hu"),
            ivc_hu=raw.get("ivc_hu"),
            portal_vein_hu=raw.get("portal_vein_hu"),
        )

        excl: Optional[str] = None
        desc_l = desc.lower()
        if modality != "CT":
            excl = f"non_ct_modality ({modality})"
        elif any(k in desc_l or k in image_type for k in NON_DIAGNOSTIC_KEYWORDS):
            excl = "non_diagnostic_scout_or_dose_or_protocol"
        elif "localizer" in image_type or "secondary" in image_type:
            excl = "localizer_or_secondary_capture"
        elif slice_count < min_diagnostic_slices:
            excl = f"insufficient_slices ({slice_count} < {min_diagnostic_slices})"
        elif any(k in desc_l for k in REFORMAT_KEYWORDS) and ("mpr range" in desc_l or plane in {"coronal", "sagittal"}):
            excl = f"non_axial_reformat ({plane})"
        elif plane in {"coronal", "sagittal"}:
            excl = f"non_axial_plane ({plane})"

        preliminary.append(
            SeriesTriageItem(
                series_uid=uid,
                series_path=spath,
                modality=modality,
                series_description=desc,
                slice_count=slice_count,
                slice_thickness_mm=thickness_f,
                plane=plane,
                kept=(excl is None),
                exclusion_reason=excl,
                contrast_phase=phase_info["phase"],
                contrast_phase_confidence=phase_info["confidence"],
                contrast_bolus_agent=raw.get("contrast_bolus_agent"),
                acquisition_time=str(raw.get("acquisition_time")) if raw.get("acquisition_time") is not None else None,
                aorta_hu=float(raw["aorta_hu"]) if raw.get("aorta_hu") is not None else None,
            )
        )

    kept = [s for s in preliminary if s.kept]
    excluded = [s for s in preliminary if not s.kept]

    # Fallback: if no pure axial >= min_diagnostic_slices survived, relax plane filter only if >= min_diagnostic_slices exist
    if not kept:
        fallback_kept: List[SeriesTriageItem] = []
        remaining_excl: List[SeriesTriageItem] = []
        for s in excluded:
            if s.modality == "CT" and s.slice_count >= min_diagnostic_slices and "non_diagnostic" not in (s.exclusion_reason or ""):
                fallback_kept.append(
                    SeriesTriageItem(**{**s.to_dict(), "kept": True, "exclusion_reason": None})
                )
            else:
                remaining_excl.append(s)
        kept = fallback_kept
        excluded = remaining_excl

    primary = select_primary_reference_series(kept)
    return {
        "total_series_scanned": len(preliminary),
        "kept_series_count": len(kept),
        "excluded_series_count": len(excluded),
        "kept_series": [s.to_dict() for s in kept],
        "excluded_series": [s.to_dict() for s in excluded],
        "primary_reference_uid": primary["series_uid"] if primary else None,
        "phases_present": sorted({s.contrast_phase for s in kept}),
    }


def select_primary_reference_series(
    kept_series: Sequence[SeriesTriageItem | Dict[str, Any]],
) -> Optional[Dict[str, Any]]:
    """
    Pick the optimal 3D reference volume for multi-phase registration & segmentation:
      Priority 1: `portal_venous` axial with slice thickness closest to 1.5–2.5 mm
      Priority 2: `non_contrast` axial
      Priority 3: `arterial` axial
      Priority 4: highest slice-count axial series
    """
    if not kept_series:
        return None
    items = [s.to_dict() if isinstance(s, SeriesTriageItem) else dict(s) for s in kept_series]

    phase_priority = {"portal_venous": 0, "non_contrast": 1, "arterial": 2, "delayed": 3}

    def _score(item: Dict[str, Any]) -> Tuple[int, int, float, int]:
        p_rank = phase_priority.get(str(item.get("contrast_phase", "")).lower(), 4)
        thick = item.get("slice_thickness_mm")
        in_diag_band = 0 if (thick is not None and 1.25 <= float(thick) <= 3.0) else 1
        thick_dist = abs(float(thick) - 2.0) if thick is not None else 5.0
        return (p_rank, in_diag_band, thick_dist, -int(item.get("slice_count", 0)))

    return sorted(items, key=_score)[0]


def scan_study_directory(study_dir: str | Path, min_diagnostic_slices: int = 30) -> Dict[str, Any]:
    """
    Inspect a multi-series study directory (e.g. `PA1/ST0/` containing SE* folders or mixed `.dcm` files),
    extract lightweight DICOM headers (`stop_before_pixels=True`), and run `triage_study_series`.
    """
    import pydicom

    root = Path(study_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Study directory not found: {root}")

    # Group DICOM files by subdirectory or SeriesInstanceUID
    grouped: Dict[str, List[Path]] = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and (p.suffix.lower() == ".dcm" or not p.suffix):
            try:
                ds = pydicom.dcmread(str(p), stop_before_pixels=True)
            except Exception:
                continue
            suid = str(getattr(ds, "SeriesInstanceUID", p.parent.name))
            grouped.setdefault(suid, []).append(p)

    descriptors: List[Dict[str, Any]] = []
    for suid, files in grouped.items():
        first = pydicom.dcmread(str(files[0]), stop_before_pixels=True)
        img_type_val = getattr(first, "ImageType", [])
        if isinstance(img_type_val, (list, tuple)):
            img_type_str = "\\".join(str(x) for x in img_type_val)
        else:
            img_type_str = str(img_type_val)

        iop = getattr(first, "ImageOrientationPatient", None)
        iop_list = [float(x) for x in iop] if iop is not None and len(iop) >= 6 else None
        thick = getattr(first, "SliceThickness", None)

        descriptors.append(
            {
                "series_uid": suid,
                "series_path": str(files[0].parent),
                "modality": str(getattr(first, "Modality", "CT")),
                "series_description": str(getattr(first, "SeriesDescription", files[0].parent.name)),
                "image_type": img_type_str,
                "slice_count": len(files),
                "slice_thickness_mm": float(thick) if thick is not None else None,
                "image_orientation_patient": iop_list,
                "contrast_bolus_agent": str(getattr(first, "ContrastBolusAgent", "") or ""),
                "acquisition_time": getattr(first, "AcquisitionTime", None),
            }
        )
    return triage_study_series(descriptors, min_diagnostic_slices=min_diagnostic_slices)


def resample_volume_preserving_hu(
    volume_hu_xyz: Any,
    spacing_mm: Tuple[float, float, float],
    target_spacing_mm: Tuple[float, float, float] = (2.0, 2.0, 2.0),
) -> Tuple[Any, Tuple[float, float, float]]:
    """
    Safely resample a 3D HU CT volume (e.g., ultra-thin 0.6 mm / 1,001-slice series) to
    diagnostic spacing (`1.5–2.5 mm`) while preserving exact Hounsfield Units (`-1024 HU` pad).
    """
    import numpy as np
    import SimpleITK as sitk

    arr_xyz = np.asarray(volume_hu_xyz, dtype=np.float32)
    arr_zyx = np.transpose(arr_xyz, (2, 1, 0))
    img = sitk.GetImageFromArray(arr_zyx)
    img.SetSpacing((float(spacing_mm[0]), float(spacing_mm[1]), float(spacing_mm[2])))

    orig_size = img.GetSize()
    orig_sp = img.GetSpacing()
    new_size = [
        max(1, int(round(orig_size[i] * orig_sp[i] / float(target_spacing_mm[i]))))
        for i in range(3)
    ]
    resampler = sitk.ResampleImageFilter()
    resampler.SetOutputSpacing([float(x) for x in target_spacing_mm])
    resampler.SetSize(new_size)
    resampler.SetOutputDirection(img.GetDirection())
    resampler.SetOutputOrigin(img.GetOrigin())
    resampler.SetTransform(sitk.Transform())
    resampler.SetDefaultPixelValue(-1024.0)
    resampler.SetInterpolator(sitk.sitkLinear)

    resampled = resampler.Execute(img)
    out_zyx = sitk.GetArrayFromImage(resampled).astype(np.float32)
    out_xyz = np.transpose(out_zyx, (2, 1, 0))
    return out_xyz, tuple(float(x) for x in target_spacing_mm)


def build_resampled_affine(
    orig_affine: Any,
    old_spacing_mm: Tuple[float, float, float],
    new_spacing_mm: Tuple[float, float, float],
) -> Any:
    """
    Build a 4x4 affine matrix matching a resampled 3D grid by scaling each axis
    direction column to `new_spacing_mm[axis]` while preserving exact origin and
    orientation unit vectors. Works with both NumPy arrays and pure-Python 4x4 lists.
    """
    sx, sy, sz = (float(new_spacing_mm[0]), float(new_spacing_mm[1]), float(new_spacing_mm[2]))
    ox, oy, oz = (float(old_spacing_mm[0]), float(old_spacing_mm[1]), float(old_spacing_mm[2]))
    new_sp = (sx, sy, sz)
    old_sp = (ox, oy, oz)

    # Extract 4x4 rows cleanly from ndarray, list, or None
    if orig_affine is None:
        mat = [
            [sx, 0.0, 0.0, 0.0],
            [0.0, sy, 0.0, 0.0],
            [0.0, 0.0, sz, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    else:
        mat = [[float(orig_affine[r][c]) for c in range(4)] for r in range(4)]
        for col in range(3):
            col_vec = [mat[0][col], mat[1][col], mat[2][col]]
            norm = math.sqrt(col_vec[0] ** 2 + col_vec[1] ** 2 + col_vec[2] ** 2)
            if norm > 1e-8:
                scale = new_sp[col] / norm
                for r in range(3):
                    mat[r][col] = col_vec[r] * scale
            else:
                denom = old_sp[col] if old_sp[col] > 1e-8 else 1.0
                for r in range(3):
                    mat[r][col] = (new_sp[col] / denom) if r == col else 0.0
        mat[3] = [0.0, 0.0, 0.0, 1.0]

    try:
        import numpy as np

        return np.asarray(mat, dtype=np.float64)
    except ImportError:
        return mat


def write_canonical_reference_nifti(
    volume_hu_xyz: Any,
    affine: Any,
    output_path: str | Path,
) -> Path:
    """
    Persist the canonical working 3D HU volume + matching affine once as a `.nii.gz`
    file so TotalSegmentator, MONAI WholeBody, Merlin, and nnU-Net share one identical
    coordinate grid.
    """
    import nibabel as nib
    import numpy as np

    dest = Path(output_path).expanduser().resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    vol = np.asarray(volume_hu_xyz, dtype=np.float32)
    aff = np.asarray(affine, dtype=np.float64) if affine is not None else np.eye(4, dtype=np.float64)
    nii = nib.Nifti1Image(vol, aff)
    nib.save(nii, str(dest))
    return dest


def prepare_dual_resolution_volume(
    volume_hu_xyz: Any,
    orig_spacing_mm: Tuple[float, float, float],
    orig_affine: Any,
    cache_dir: str | Path,
    coarse_spacing_mm: float = 2.0,
    series_uid: str = "primary",
    contrast_phase: str = "indeterminate",
    nifti_path: Optional[str | Path] = None,
    enable_dual_res: bool = True,
) -> Tuple[Any, Tuple[float, float, float], Any, Optional[Any]]:
    """
    OmniRad SI v4.0 Dual-Resolution Volume Splitter:
      1. When `enable_dual_res` is True, writes the un-resampled native-resolution HU volume
         (typically 0.625–1.25 mm) to disk memmap inside `cache_dir` returning `NativeVolumeRef`.
      2. Resamples a coarse copy to `(coarse_spacing_mm, coarse_spacing_mm, coarse_spacing_mm)`
         for fast whole-organ volumetry whenever `min(orig_spacing_mm) < coarse_spacing_mm`.
    Returns `(coarse_hu, coarse_spacing_mm_tuple, coarse_affine, native_volume_ref)`.
    """
    from pipeline.ingest_preprocess import write_native_hu_memmap

    native_ref = None
    aff_list = orig_affine.tolist() if hasattr(orig_affine, "tolist") else [[float(v) for v in row] for row in orig_affine]
    if enable_dual_res:
        native_ref = write_native_hu_memmap(
            volume_hu=volume_hu_xyz,
            spacing_mm=orig_spacing_mm,
            affine_4x4=aff_list,
            cache_dir=cache_dir,
            series_uid=series_uid,
            contrast_phase=contrast_phase,
            nifti_path=nifti_path,
        )

    tgt = float(coarse_spacing_mm)
    if min(float(s) for s in orig_spacing_mm) < min(tgt, 1.0) or (enable_dual_res and min(float(s) for s in orig_spacing_mm) < tgt - 0.1):
        coarse_hu, coarse_sp = resample_volume_preserving_hu(
            volume_hu_xyz, orig_spacing_mm, target_spacing_mm=(tgt, tgt, tgt)
        )
        coarse_aff = build_resampled_affine(orig_affine, orig_spacing_mm, coarse_sp)
        return coarse_hu, coarse_sp, coarse_aff, native_ref

    return volume_hu_xyz, orig_spacing_mm, orig_affine, native_ref


def coregister_phase_to_reference(
    fixed_volume_hu_xyz: Any,
    fixed_spacing_mm: Tuple[float, float, float],
    moving_volume_hu_xyz: Any,
    moving_spacing_mm: Tuple[float, float, float],
    enable_rigid_registration: bool = True,
) -> Dict[str, Any]:
    """
    Co-register a secondary contrast phase (`moving`) onto the reference phase (`fixed`) grid
    using SimpleITK Mattes Mutual Information rigid registration, falling back cleanly to
    physical-space resampling if shapes match identically or registration diverges.
    """
    import numpy as np
    import SimpleITK as sitk

    fixed_xyz = np.asarray(fixed_volume_hu_xyz, dtype=np.float32)
    moving_xyz = np.asarray(moving_volume_hu_xyz, dtype=np.float32)

    fixed_img = sitk.GetImageFromArray(np.transpose(fixed_xyz, (2, 1, 0)))
    fixed_img.SetSpacing([float(x) for x in fixed_spacing_mm])

    moving_img = sitk.GetImageFromArray(np.transpose(moving_xyz, (2, 1, 0)))
    moving_img.SetSpacing([float(x) for x in moving_spacing_mm])

    method = "physical_resample"
    if enable_rigid_registration:
        try:
            initial_tx = sitk.CenteredTransformInitializer(
                fixed_img,
                moving_img,
                sitk.Euler3DTransform(),
                sitk.CenteredTransformInitializerFilter.GEOMETRY,
            )
            reg = sitk.ImageRegistrationMethod()
            reg.SetMetricAsMattesMutualInformation(numberOfHistogramBins=32)
            reg.SetMetricSamplingStrategy(reg.RANDOM)
            reg.SetMetricSamplingPercentage(0.02)
            reg.SetInterpolator(sitk.sitkLinear)
            reg.SetOptimizerAsGradientDescent(
                learningRate=1.0,
                numberOfIterations=40,
                convergenceMinimumValue=1e-5,
                convergenceWindowSize=8,
            )
            reg.SetOptimizerScalesFromPhysicalShift()
            reg.SetShrinkFactorsPerLevel(shrinkFactors=[4, 2])
            reg.SetSmoothingSigmasPerLevel(smoothingSigmas=[2, 1])
            reg.SmoothingSigmasAreSpecifiedInPhysicalUnitsOn()
            reg.SetInitialTransform(initial_tx, inPlace=False)
            final_tx = reg.Execute(fixed_img, moving_img)
            registered_img = sitk.Resample(
                moving_img,
                fixed_img,
                final_tx,
                sitk.sitkLinear,
                -1024.0,
                moving_img.GetPixelID(),
            )
            method = "sitk_rigid_mattes_mi"
        except Exception:
            registered_img = sitk.Resample(
                moving_img,
                fixed_img,
                sitk.Transform(),
                sitk.sitkLinear,
                -1024.0,
                moving_img.GetPixelID(),
            )
            method = "physical_resample_fallback"
    else:
        registered_img = sitk.Resample(
            moving_img,
            fixed_img,
            sitk.Transform(),
            sitk.sitkLinear,
            -1024.0,
            moving_img.GetPixelID(),
        )

    out_zyx = sitk.GetArrayFromImage(registered_img).astype(np.float32)
    out_xyz = np.transpose(out_zyx, (2, 1, 0)).astype(np.float32, copy=False)
    del fixed_img, moving_img, registered_img, out_zyx
    return {"registered_volume_hu_xyz": out_xyz, "method": method}


def load_and_coregister_secondary_series(
    kept_series: Sequence[Dict[str, Any]],
    primary_series_path: Path,
    reference_volume_hu_xyz: Any,
    reference_spacing_mm: Tuple[float, float, float],
    window_preset: str = "soft_tissue",
    anonymize_dicom: bool = False,
    loader_fn: Optional[Callable[[Path], Any]] = None,
    coregister_fn: Optional[Callable[..., Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """
    Sequentially load and co-register secondary contrast series strictly one at a time in
    lossless `np.float32` HU space, immediately freeing each raw 1,000-slice array + running
    `gc.collect()` before reading the next series so peak CPU RAM stays well under 12.7 GB.
    """
    from pipeline.ingest_preprocess import load_and_preprocess_ct

    active_loader = loader_fn or (
        lambda p: load_and_preprocess_ct(p, window_preset=window_preset, anonymize_dicom=anonymize_dicom)
    )
    active_coreg = coregister_fn or coregister_phase_to_reference

    phase_hu_volumes: Dict[str, Any] = {}
    ref_resolved = Path(primary_series_path).expanduser().resolve()

    for s_item in kept_series:
        s_path_str = s_item.get("series_path")
        s_phase = str(s_item.get("contrast_phase") or "indeterminate")
        if not s_path_str or s_phase in phase_hu_volumes:
            continue
        sec_path = Path(s_path_str).expanduser().resolve()
        if sec_path == ref_resolved:
            phase_hu_volumes[s_phase] = reference_volume_hu_xyz
            continue

        sec = None
        sec_hu = None
        reg = None
        try:
            sec = active_loader(sec_path)
            # Free normalized float32 tensor immediately; only raw lossless float32 HU is needed for registration
            if hasattr(sec, "volume_normalized"):
                sec.volume_normalized = None
            sec_hu = getattr(sec, "volume_hu", None)
            sec_sp = getattr(sec, "spacing_mm", reference_spacing_mm)
            if sec_hu is not None:
                reg = active_coreg(reference_volume_hu_xyz, reference_spacing_mm, sec_hu, sec_sp)
                reg_vol = reg.get("registered_volume_hu_xyz")
                if reg_vol is not None:
                    try:
                        import numpy as np

                        reg_vol = np.asarray(reg_vol, dtype=np.float32)
                    except ImportError:
                        pass
                    phase_hu_volumes[s_phase] = reg_vol
        except Exception:
            continue
        finally:
            del sec_hu, sec, reg
            gc.collect()

    return phase_hu_volumes


def _mean_masked_hu(volume_hu: Any, mask: Any) -> Optional[float]:
    try:
        import numpy as np

        m = np.asarray(mask) > 0
        if not m.any():
            return None
        v = np.asarray(volume_hu, dtype=np.float32)[m]
        return float(v.mean())
    except ImportError:
        vals: List[float] = []
        nx = len(mask)
        ny = len(mask[0]) if nx else 0
        nz = len(mask[0][0]) if ny else 0
        for x in range(nx):
            for y in range(ny):
                for z in range(nz):
                    if mask[x][y][z]:
                        vals.append(float(volume_hu[x][y][z]))
        return (sum(vals) / len(vals)) if vals else None


def compute_multiphase_enhancement_curve(
    lesion_mask: Any,
    phase_hu_volumes: Dict[str, Any],
) -> Dict[str, Any]:
    """
    Compute multi-phase HU attenuation curve & enhancement/washout flags for one 3D lesion mask.
    Supports both NumPy 3D arrays and pure-Python nested 3D lists.
    """
    hu_nc = _mean_masked_hu(phase_hu_volumes["non_contrast"], lesion_mask) if "non_contrast" in phase_hu_volumes else None
    hu_art = _mean_masked_hu(phase_hu_volumes["arterial"], lesion_mask) if "arterial" in phase_hu_volumes else None
    hu_pv = _mean_masked_hu(phase_hu_volumes["portal_venous"], lesion_mask) if "portal_venous" in phase_hu_volumes else None
    hu_del = _mean_masked_hu(phase_hu_volumes["delayed"], lesion_mask) if "delayed" in phase_hu_volumes else None

    art_delta = round(hu_art - hu_nc, 2) if (hu_art is not None and hu_nc is not None) else None
    pv_delta = round(hu_pv - hu_nc, 2) if (hu_pv is not None and hu_nc is not None) else None
    washout_delta = round(hu_art - hu_pv, 2) if (hu_art is not None and hu_pv is not None) else None
    delayed_washout_delta = round(hu_art - hu_del, 2) if (hu_art is not None and hu_del is not None) else None

    venous_washout_flag = bool(
        (art_delta is not None and art_delta >= 20.0)
        and (
            (washout_delta is not None and washout_delta >= 15.0)
            or (delayed_washout_delta is not None and delayed_washout_delta >= 15.0)
        )
    )

    all_vals = [x for x in (hu_nc, hu_art, hu_pv, hu_del) if x is not None]
    max_delta = max([abs(d) for d in (art_delta, pv_delta) if d is not None], default=0.0)

    if len(all_vals) >= 2 and all(-10.0 <= v <= 22.0 for v in all_vals) and max_delta < 15.0:
        pattern = "non_enhancing_cyst_range"
    elif venous_washout_flag:
        pattern = "arterial_hyperenhancing_with_washout"
    elif len(all_vals) >= 2 and max_delta >= 20.0:
        pattern = "progressive_or_venous_enhancing"
    elif len(all_vals) == 1:
        pattern = "indeterminate_single_phase"
    else:
        pattern = "hypovascular_solid" if (hu_pv is not None and hu_pv < 55.0) else "minimal_enhancement"

    return {
        "hu_non_contrast": round(hu_nc, 2) if hu_nc is not None else None,
        "hu_arterial": round(hu_art, 2) if hu_art is not None else None,
        "hu_portal_venous": round(hu_pv, 2) if hu_pv is not None else None,
        "hu_delayed": round(hu_del, 2) if hu_del is not None else None,
        "arterial_enhancement_delta": art_delta,
        "venous_enhancement_delta": pv_delta,
        "venous_washout_delta": washout_delta,
        "venous_washout_flag": venous_washout_flag,
        "enhancement_pattern": pattern,
    }
