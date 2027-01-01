"""
Lab-Ready DICOM Series Ingestion, Validation, HU Conversion & PHI Anonymization.

What this module does:
  1. Accepts a directory of `.dcm` slices and validates that it contains a single,
     coherent 3D CT series (rejecting non-CT modalities such as MR/CR/SC, empty
     folders, and mixed multi-series directories with clear descriptive errors).
  2. Sorts slices strictly by `ImagePositionPatient[2]` (falling back to
     `InstanceNumber` when Z position is unavailable) and verifies uniform axial
     slice spacing.
  3. Converts stored pixel integers deterministically to **Hounsfield Units (HU)**
     via `pixel_array * RescaleSlope + RescaleIntercept`.
  4. Supports `--anonymize-dicom` / `anonymize=True` to strip patient-identifying PHI
     DICOM tags (`PatientName`, `PatientID`, `PatientBirthDate`, `InstitutionName`,
     `AccessionNumber`, etc.) before saving working NIfTI volumes or JSON metadata.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


PHI_TAGS_TO_STRIP: Tuple[str, ...] = (
    "PatientName",
    "PatientID",
    "PatientBirthDate",
    "PatientSex",
    "PatientAge",
    "PatientAddress",
    "OtherPatientIDs",
    "OtherPatientNames",
    "InstitutionName",
    "InstitutionAddress",
    "AccessionNumber",
    "ReferringPhysicianName",
    "PerformingPhysicianName",
    "OperatorsName",
    "StudyID",
)


@dataclass(frozen=True)
class DicomSeriesInfo:
    """Validated DICOM CT series metadata (with optional PHI anonymization applied)."""

    source_dir: str
    slice_count: int
    modality: str
    series_instance_uid: str
    spacing_mm: Tuple[float, float, float]
    volume_shape_xyz: Tuple[int, int, int]
    anonymized: bool
    patient_id: Optional[str] = None
    study_description: Optional[str] = None
    series_description: Optional[str] = None
    working_nifti_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# -----------------------------------------------------------------------------
# Pure Testable Geometry, HU Conversion & PHI Helpers
# -----------------------------------------------------------------------------

def convert_pixels_to_hu(
    raw_pixels: Any,
    rescale_slope: float = 1.0,
    rescale_intercept: float = 0.0,
) -> Any:
    """
    Convert raw DICOM pixel values to Hounsfield Units (HU):
      HU = raw_pixels * RescaleSlope + RescaleIntercept
    Works cleanly with both Python lists/scalars (pure unit tests) and NumPy arrays.
    """
    slope = float(rescale_slope)
    intercept = float(rescale_intercept)
    if not math.isfinite(slope) or slope <= 0.0:
        raise ValueError(f"Invalid DICOM RescaleSlope={rescale_slope!r}; must be finite and > 0.")
    if not math.isfinite(intercept):
        raise ValueError(f"Invalid DICOM RescaleIntercept={rescale_intercept!r}; must be finite.")

    try:
        import numpy as np

        arr = np.asarray(raw_pixels, dtype=np.float32)
        return arr * np.float32(slope) + np.float32(intercept)
    except ImportError:
        if isinstance(raw_pixels, list):
            return [convert_pixels_to_hu(item, slope, intercept) for item in raw_pixels]
        return float(raw_pixels) * slope + intercept


def validate_ct_series_geometry(
    modalities: Sequence[str],
    series_uids: Sequence[str],
    z_positions: Sequence[Optional[float]],
    instance_numbers: Optional[Sequence[Optional[int]]] = None,
    spacing_tolerance_mm: float = 0.35,
) -> Dict[str, Any]:
    """
    Validate that a collection of DICOM slices belongs to ONE homogeneous CT series
    and return the sorted slice indices alongside verified slice spacing (dz in mm).

    Raises ValueError loudly if:
      - Fewer than 3 slices are present
      - Any slice modality is non-CT (e.g., MR, CR, DX, US, SC)
      - Multiple distinct `SeriesInstanceUID` values exist in the folder
      - Slice Z spacing is non-uniform beyond `spacing_tolerance_mm` or zero/duplicated
    """
    n = len(modalities)
    if n < 3:
        raise ValueError(
            f"DICOM CT series requires at least 3 slices for 3D analysis; found {n}."
        )
    if len(series_uids) != n or len(z_positions) != n:
        raise ValueError("Mismatched metadata list lengths passed to validate_ct_series_geometry.")

    unique_mods = {str(m).strip().upper() for m in modalities if str(m).strip()}
    if not unique_mods or unique_mods != {"CT"}:
        raise ValueError(
            f"Unsupported or mixed DICOM Modality={sorted(unique_mods)}. "
            "Only pure CT series (`Modality == 'CT'`) are accepted."
        )

    unique_series = {str(s).strip() for s in series_uids if str(s).strip()}
    if len(unique_series) != 1:
        raise ValueError(
            f"Directory contains {len(unique_series)} distinct DICOM SeriesInstanceUIDs "
            f"({sorted(unique_series)[:4]}). Provide a folder containing a single CT series."
        )

    inst_nums = list(instance_numbers) if instance_numbers is not None else [None] * n
    use_z = all(z is not None and math.isfinite(float(z)) for z in z_positions)

    if use_z:
        order = sorted(range(n), key=lambda idx: float(z_positions[idx]))  # type: ignore[arg-type]
        sorted_z = [float(z_positions[idx]) for idx in order]  # type: ignore[arg-type]
        diffs = [sorted_z[i + 1] - sorted_z[i] for i in range(len(sorted_z) - 1)]
        if any(d <= 1e-4 for d in diffs):
            raise ValueError(
                "Duplicate or zero slice Z positions detected in DICOM CT series; cannot reconstruct 3D spacing."
            )
        median_dz = sorted(diffs)[len(diffs) // 2]
        max_dev = max(abs(d - median_dz) for d in diffs)
        if max_dev > spacing_tolerance_mm:
            raise ValueError(
                f"Non-uniform CT slice spacing detected (median dz={median_dz:.3f} mm, "
                f"max deviation={max_dev:.3f} mm > tolerance {spacing_tolerance_mm:.3f} mm)."
            )
        dz_mm = float(median_dz)
    else:
        if any(num is None for num in inst_nums):
            raise ValueError(
                "DICOM slices lack both `ImagePositionPatient[2]` and `InstanceNumber`; cannot sort 3D stack."
            )
        order = sorted(range(n), key=lambda idx: int(inst_nums[idx]))  # type: ignore[arg-type]
        dz_mm = 0.0

    return {
        "sorted_indices": order,
        "series_uid": next(iter(unique_series)),
        "dz_mm": round(dz_mm, 6) if dz_mm > 0 else None,
        "sorted_by": "ImagePositionPatient[2]" if use_z else "InstanceNumber",
    }


def strip_phi_from_metadata_dict(
    meta: Dict[str, Any],
    phi_keys: Iterable[str] = PHI_TAGS_TO_STRIP,
) -> Dict[str, Any]:
    """Return a copy of `meta` with all patient-identifying PHI keys anonymized/removed."""
    cleaned = dict(meta)
    lower_phi = {k.lower() for k in phi_keys}
    for key in list(cleaned.keys()):
        if key.lower() in lower_phi or key.lower() in {"patient_id", "patient_name", "accession_number"}:
            cleaned[key] = "ANONYMIZED" if key.lower() in {"patient_id", "patientid"} else None
    return cleaned


def strip_phi_from_dicom_dataset(ds: Any) -> Any:
    """Strip standard HIPAA/DICOM PHI tags in-place on a `pydicom.Dataset`."""
    for tag in PHI_TAGS_TO_STRIP:
        if hasattr(ds, tag):
            if tag == "PatientID":
                setattr(ds, tag, "ANONYMIZED")
            else:
                try:
                    delattr(ds, tag)
                except Exception:
                    setattr(ds, tag, "")
    return ds


# -----------------------------------------------------------------------------
# Full DICOM Directory -> Validated Canonical NIfTI Volume
# -----------------------------------------------------------------------------

def ingest_dicom_series(
    dicom_dir: str | Path,
    output_nifti_path: Optional[str | Path] = None,
    anonymize: bool = False,
) -> Tuple[Path, DicomSeriesInfo]:
    """
    Read, validate, sort, convert to HU, and optionally anonymize a DICOM CT directory,
    exporting a clean `.nii.gz` file ready for MONAI / TotalSegmentator / nnU-Net / Merlin.
    """
    try:
        import nibabel as nib
        import numpy as np
        import pydicom
    except ImportError as exc:
        raise ImportError(
            "pydicom, nibabel, and numpy are required for DICOM series ingestion."
        ) from exc

    src_dir = Path(dicom_dir).expanduser().resolve()
    if not src_dir.is_dir():
        raise FileNotFoundError(f"DICOM series directory does not exist: {src_dir}")

    datasets: List[Tuple[Path, Any]] = []
    for fpath in sorted(p for p in src_dir.iterdir() if p.is_file()):
        try:
            ds = pydicom.dcmread(str(fpath), force=False)
            if hasattr(ds, "pixel_array") and hasattr(ds, "Modality"):
                datasets.append((fpath, ds))
        except Exception:
            continue

    if not datasets:
        raise ValueError(f"No readable DICOM image slices found in '{src_dir}'.")

    modalities = [str(getattr(ds, "Modality", "")).strip() for _, ds in datasets]
    series_uids = [str(getattr(ds, "SeriesInstanceUID", "")).strip() for _, ds in datasets]
    z_positions: List[Optional[float]] = []
    inst_numbers: List[Optional[int]] = []

    for _, ds in datasets:
        ipp = getattr(ds, "ImagePositionPatient", None)
        z_positions.append(float(ipp[2]) if ipp is not None and len(ipp) >= 3 else None)
        inst = getattr(ds, "InstanceNumber", None)
        inst_numbers.append(int(inst) if inst is not None else None)

    geom = validate_ct_series_geometry(
        modalities=modalities,
        series_uids=series_uids,
        z_positions=z_positions,
        instance_numbers=inst_numbers,
    )
    sorted_pairs = [datasets[idx] for idx in geom["sorted_indices"]]
    first_ds = sorted_pairs[0][1]

    px_spacing = getattr(first_ds, "PixelSpacing", None)
    if px_spacing is None or len(px_spacing) < 2:
        raise ValueError("DICOM series is missing required `PixelSpacing` tag.")
    dy_mm, dx_mm = float(px_spacing[0]), float(px_spacing[1])
    dz_mm = geom["dz_mm"]
    if dz_mm is None:
        dz_attr = getattr(first_ds, "SpacingBetweenSlices", None) or getattr(first_ds, "SliceThickness", None)
        if dz_attr is None or float(dz_attr) <= 0:
            raise ValueError("Cannot determine positive CT slice spacing (dz) from DICOM tags.")
        dz_mm = float(dz_attr)

    # Stack 2D slices converted to real Hounsfield Units -> (X=cols, Y=rows, Z=slices)
    hu_slices: List[Any] = []
    expected_shape_rc: Optional[Tuple[int, int]] = None
    for fpath, ds in sorted_pairs:
        slope = float(getattr(ds, "RescaleSlope", 1.0))
        intercept = float(getattr(ds, "RescaleIntercept", 0.0))
        hu_2d = convert_pixels_to_hu(ds.pixel_array, rescale_slope=slope, rescale_intercept=intercept)
        if expected_shape_rc is None:
            expected_shape_rc = hu_2d.shape
        elif hu_2d.shape != expected_shape_rc:
            raise ValueError(
                f"Inconsistent slice dimensions in DICOM series: '{fpath.name}' has shape "
                f"{hu_2d.shape}, expected {expected_shape_rc}."
            )
        hu_slices.append(hu_2d.T)  # (rows, cols) -> (X=cols, Y=rows)

    vol_xyz = np.stack(hu_slices, axis=2).astype(np.float32)

    # Construct LPS -> RAS spatial affine from PixelSpacing and ImagePositionPatient
    ipp0 = getattr(first_ds, "ImagePositionPatient", [0.0, 0.0, 0.0])
    affine = np.array(
        [
            [-dx_mm, 0.0, 0.0, -float(ipp0[0])],
            [0.0, -dy_mm, 0.0, -float(ipp0[1])],
            [0.0, 0.0, dz_mm, float(ipp0[2])],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    if anonymize:
        for _, ds in sorted_pairs:
            strip_phi_from_dicom_dataset(ds)

    out_nifti = (
        Path(output_nifti_path).expanduser().resolve()
        if output_nifti_path
        else (src_dir.parent / f"{src_dir.name}_ingested.nii.gz").resolve()
    )
    out_nifti.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(vol_xyz, affine), str(out_nifti))

    def _safe_str(attr: str) -> Optional[str]:
        v = getattr(first_ds, attr, None)
        return str(v).strip() if v is not None and str(v).strip() else None

    info = DicomSeriesInfo(
        source_dir=str(src_dir),
        slice_count=len(sorted_pairs),
        modality="CT",
        series_instance_uid=geom["series_uid"],
        spacing_mm=(round(dx_mm, 6), round(dy_mm, 6), round(dz_mm, 6)),
        volume_shape_xyz=(int(vol_xyz.shape[0]), int(vol_xyz.shape[1]), int(vol_xyz.shape[2])),
        anonymized=anonymize,
        patient_id="ANONYMIZED" if anonymize else _safe_str("PatientID"),
        study_description=None if anonymize else _safe_str("StudyDescription"),
        series_description=_safe_str("SeriesDescription"),
        working_nifti_path=str(out_nifti),
    )
    return out_nifti, info
