"""
Deterministic 3D Medical Image Ingestion & Preprocessing (MONAI + nibabel + pydicom).

What this module does:
  1. Loads a real 3D CT scan from either a NIfTI file (`.nii` / `.nii.gz`) or a
     DICOM series directory using MONAI transforms (`LoadImage`, `EnsureChannelFirst`,
     `Orientation`, optional `Spacing`, and `ScaleIntensityRanged`).
  2. Extracts real scan metadata: modality, original volume shape, physical voxel
     spacing `(dx, dy, dz)` in millimeters, and the 4x4 spatial affine matrix.
  3. Applies a clinical CT Hounsfield Unit (HU) windowing preset (e.g., lung
     `[-1000, 400]` or soft-tissue `[-150, 250]`) normalized cleanly to `[0.0, 1.0]`.
  4. Renders orthogonal axial/coronal/sagittal PNG key slices (plus a combined
     `key_slices.png` montage) for multimodal clinical reasoning in MedGemma 1.5 4B.
  5. Fails loudly with an exact error if the input path is missing, unreadable,
     non-3D, or contains invalid/non-positive voxel spacing.

Zero dummy data, zero fabricated spacing, and zero mock volumes are ever produced.
"""

from __future__ import annotations

import argparse
import array
import contextlib
import json
import math
import mmap
import re
import shutil
import sys
import tempfile
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

from pipeline.schemas import NativeVolumeRef


# -----------------------------------------------------------------------------
# Clinical CT Hounsfield Unit (HU) Windowing Presets
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class WindowPreset:
    """Clinical Hounsfield Unit intensity window for CT normalization."""

    name: str
    min_hu: float
    max_hu: float
    description: str


CT_WINDOW_PRESETS: Dict[str, WindowPreset] = {
    "lung": WindowPreset(
        name="lung",
        min_hu=-1000.0,
        max_hu=400.0,
        description="Lung parenchyma, airways, and pulmonary nodules (HU [-1000, 400]).",
    ),
    "soft_tissue": WindowPreset(
        name="soft_tissue",
        min_hu=-150.0,
        max_hu=250.0,
        description="Abdominal/mediastinal soft tissues, liver, kidney, and masses (HU [-150, 250]).",
    ),
    "liver": WindowPreset(
        name="liver",
        min_hu=-50.0,
        max_hu=200.0,
        description="Focused hepatic parenchyma and focal liver lesions (HU [-50, 200]).",
    ),
    "bone": WindowPreset(
        name="bone",
        min_hu=-500.0,
        max_hu=1500.0,
        description="Cortical and trabecular bone structures (HU [-500, 1500]).",
    ),
    "brain": WindowPreset(
        name="brain",
        min_hu=0.0,
        max_hu=80.0,
        description="Brain parenchyma and acute intracranial hemorrhage (HU [0, 80]).",
    ),
}


# -----------------------------------------------------------------------------
# Strongly Typed Metadata & Output Containers
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class StudyMetadata:
    """Real imaging metadata extracted from the loaded DICOM/NIfTI scan."""

    input_path: str
    input_format: str  # "nifti" or "dicom_series"
    modality: str
    original_shape: Tuple[int, int, int]
    preprocessed_shape: Tuple[int, int, int]
    original_spacing_mm: Tuple[float, float, float]
    preprocessed_spacing_mm: Tuple[float, float, float]
    target_orientation: str
    affine: List[List[float]]
    window_preset: str
    window_hu_range: Tuple[float, float]
    patient_id: Optional[str] = None
    study_description: Optional[str] = None
    series_description: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        """Serialize metadata to a JSON-safe dictionary."""
        return asdict(self)


@dataclass
class PreprocessedStudy:
    """Container holding the normalized 3D volume, raw HU volume, affine, spacing, and metadata."""

    volume_normalized: Any  # np.ndarray of shape (X, Y, Z), dtype float32, range [0.0, 1.0]
    affine: Any             # np.ndarray of shape (4, 4), dtype float64
    spacing_mm: Tuple[float, float, float]
    metadata: StudyMetadata
    volume_hu: Optional[Any] = None  # np.ndarray of shape (X, Y, Z), dtype float32, raw CT HU values
    native_volume_ref: Optional[NativeVolumeRef] = None


# -----------------------------------------------------------------------------
# Cloud-Safe Native-Resolution Disk Memmap Store (OmniRad SI v4.0 Sprint 1)
# -----------------------------------------------------------------------------

_CLOUD_PATH_TOKENS = (
    "my drive",
    "mydrive",
    "/content/drive",
    "googledrive",
    "google drive",
    "onedrive",
    "dropbox",
    "icloud",
    "gdrive",
)


def is_cloud_synced_path(path: str | Path) -> bool:
    """Return True if `path` resides inside a cloud-synced folder (DriveFS, OneDrive, Dropbox, etc.)."""
    raw = str(path or "").strip()
    if not raw:
        return False
    norm = raw.replace("\\", "/").lower()
    if norm.startswith("g:/"):
        return True
    return any(tok in norm for tok in _CLOUD_PATH_TOKENS)


def _safe_uid_slug(text: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9._-]+", "_", str(text or "primary")).strip("._-")
    return slug[:64] or "primary"


def resolve_native_cache_dir(
    temp_dir: Optional[str | Path] = None,
    run_tag: Optional[str] = None,
    min_free_bytes: int = 1_500_000_000,
) -> Path:
    """
    Resolve a local, non-cloud-synced directory for `native_cache/`.
      - Rejects cloud-synced explicit `--temp-dir` paths loudly (`ValueError`).
      - Uses system temp (`tempfile.gettempdir()`) when non-cloud and >= `min_free_bytes` free.
      - Falls back cleanly to `<repo_parent>/.omnirad_temp/native_cache` when system temp
        lacks space (e.g., low-space `C:\\` on Windows workstations).
    """
    tag = _safe_uid_slug(run_tag or uuid.uuid4().hex[:12])
    if temp_dir is not None:
        base = Path(temp_dir).expanduser().resolve()
        if is_cloud_synced_path(base):
            raise ValueError(
                f"Refusing to place native_cache inside cloud-synced path '{base}'. "
                "Provide a local disk path via --temp-dir."
            )
        target = base / "native_cache" / tag
        target.mkdir(parents=True, exist_ok=True)
        return target

    sys_tmp = Path(tempfile.gettempdir()).expanduser().resolve()
    use_base: Optional[Path] = None
    if not is_cloud_synced_path(sys_tmp):
        try:
            if shutil.disk_usage(sys_tmp).free >= int(min_free_bytes):
                use_base = sys_tmp / "omnirad_native_cache"
        except OSError:
            pass

    if use_base is None:
        repo_parent = Path(__file__).resolve().parent.parent.parent
        candidate = repo_parent / ".omnirad_temp" / "native_cache"
        if is_cloud_synced_path(candidate):
            raise RuntimeError(
                "No suitable local non-cloud-synced temp directory found for native_cache. "
                "Specify --temp-dir explicitly."
            )
        use_base = candidate

    target = use_base / tag
    target.mkdir(parents=True, exist_ok=True)
    return target


def _infer_shape_3d(vol: Any) -> Tuple[int, int, int]:
    shape = getattr(vol, "shape", None)
    if shape is not None and len(shape) == 3:
        return (int(shape[0]), int(shape[1]), int(shape[2]))
    nx = len(vol)
    ny = len(vol[0]) if nx else 0
    nz = len(vol[0][0]) if ny else 0
    return (nx, ny, nz)


def _flatten_volume_to_f32_file(volume_hu: Any, dest_path: Path) -> Tuple[Tuple[int, int, int], int, str]:
    """Stream a 3D HU volume (NumPy ndarray or nested Python list) into raw C-order float32 file."""
    shape = _infer_shape_3d(volume_hu)
    nx, ny, nz = shape
    if nx <= 0 or ny <= 0 or nz <= 0:
        raise ValueError(f"Cannot persist empty 3D volume of shape {shape} to memmap.")
    try:
        import numpy as np

        arr = np.asarray(volume_hu, dtype=np.float32)
        mm = np.memmap(str(dest_path), dtype=np.float32, mode="w+", shape=shape)
        mm[...] = arr
        mm.flush()
        del mm
        size_bytes = int(dest_path.stat().st_size)
        return shape, size_bytes, "numpy_memmap"
    except ImportError:
        with open(dest_path, "wb") as fh:
            for x in range(nx):
                plane = volume_hu[x]
                row_vals = array.array("f")
                for y in range(ny):
                    row_vals.extend(float(v) for v in plane[y])
                if sys.byteorder != "little":
                    row_vals.byteswap()
                row_vals.tofile(fh)
        size_bytes = int(dest_path.stat().st_size)
        return shape, size_bytes, "binary_f32_mmap"


def write_native_hu_memmap(
    volume_hu: Any,
    spacing_mm: Sequence[float],
    affine_4x4: Sequence[Sequence[float]],
    cache_dir: str | Path,
    series_uid: str = "primary",
    contrast_phase: str = "indeterminate",
    nifti_path: Optional[str | Path] = None,
    orientation_axcodes: str = "RAS",
) -> NativeVolumeRef:
    """
    Persist a native-resolution 3D CT HU volume to a local non-cloud-synced raw float32
    memory-mapped file (`<series_uid>.f32.mmap`) plus JSON sidecar, returning `NativeVolumeRef`.
    """
    cdir = Path(cache_dir).expanduser().resolve()
    if is_cloud_synced_path(cdir):
        raise ValueError(f"Refusing to write native memmap inside cloud-synced path '{cdir}'.")
    cdir.mkdir(parents=True, exist_ok=True)
    validated_sp = validate_spacing_mm(
        (float(spacing_mm[0]), float(spacing_mm[1]), float(spacing_mm[2])),
        label="native",
    )
    uid_slug = _safe_uid_slug(series_uid)
    mmap_path = cdir / f"{uid_slug}.f32.mmap"
    shape, size_bytes, backend = _flatten_volume_to_f32_file(volume_hu, mmap_path)
    aff_list = [[float(v) for v in row] for row in affine_4x4]

    ref = NativeVolumeRef(
        series_uid=str(series_uid),
        memmap_path=str(mmap_path),
        nifti_path=str(nifti_path) if nifti_path is not None else None,
        shape_xyz=shape,
        spacing_mm=validated_sp,
        affine_4x4=tuple(tuple(row) for row in aff_list),  # type: ignore[arg-type]
        dtype="float32",
        contrast_phase=str(contrast_phase or "indeterminate"),
        orientation_axcodes=str(orientation_axcodes or "RAS"),
        size_bytes=size_bytes,
        storage_backend=backend,
    )
    sidecar = cdir / f"{uid_slug}.f32.meta.json"
    sidecar.write_text(json.dumps(ref.to_dict(), indent=2), encoding="utf-8")
    return ref


def extract_native_roi_crop(
    native_ref: NativeVolumeRef,
    bbox_xyz_native: Sequence[int],
    pad_mm: float = 0.0,
) -> Dict[str, Any]:
    """
    Slice a padded 3D ROI crop directly from the disk-backed native float32 memmap without
    loading the full volume into RAM. Always closes the mmap handle cleanly in `finally:`.
    """
    if len(bbox_xyz_native) != 6:
        raise ValueError(f"Expected 6-tuple native bbox, got {bbox_xyz_native!r}")
    mmap_path = Path(native_ref.memmap_path)
    if not mmap_path.is_file():
        raise FileNotFoundError(f"Native memmap file not found: {mmap_path}")

    nx, ny, nz = native_ref.shape_xyz
    dx, dy, dz = native_ref.spacing_mm
    px = int(math.ceil(max(0.0, float(pad_mm)) / dx)) if pad_mm > 0.0 else 0
    py = int(math.ceil(max(0.0, float(pad_mm)) / dy)) if pad_mm > 0.0 else 0
    pz = int(math.ceil(max(0.0, float(pad_mm)) / dz)) if pad_mm > 0.0 else 0

    x0 = max(0, min(nx - 1, int(bbox_xyz_native[0]) - px))
    x1 = max(x0, min(nx - 1, int(bbox_xyz_native[1]) + px))
    y0 = max(0, min(ny - 1, int(bbox_xyz_native[2]) - py))
    y1 = max(y0, min(ny - 1, int(bbox_xyz_native[3]) + py))
    z0 = max(0, min(nz - 1, int(bbox_xyz_native[4]) - pz))
    z1 = max(z0, min(nz - 1, int(bbox_xyz_native[5]) + pz))

    crop_bbox = (x0, x1, y0, y1, z0, z1)
    aff = native_ref.affine_4x4
    crop_origin_mm = (
        aff[0][0] * x0 + aff[0][1] * y0 + aff[0][2] * z0 + aff[0][3],
        aff[1][0] * x0 + aff[1][1] * y0 + aff[1][2] * z0 + aff[1][3],
        aff[2][0] * x0 + aff[2][1] * y0 + aff[2][2] * z0 + aff[2][3],
    )
    crop_affine = (
        (aff[0][0], aff[0][1], aff[0][2], crop_origin_mm[0]),
        (aff[1][0], aff[1][1], aff[1][2], crop_origin_mm[1]),
        (aff[2][0], aff[2][1], aff[2][2], crop_origin_mm[2]),
        (0.0, 0.0, 0.0, 1.0),
    )

    try:
        import numpy as np

        mm = np.memmap(str(mmap_path), dtype=np.float32, mode="r", shape=native_ref.shape_xyz)
        try:
            crop_hu: Any = np.array(mm[x0 : x1 + 1, y0 : y1 + 1, z0 : z1 + 1], dtype=np.float32, copy=True)
        finally:
            del mm
    except ImportError:
        row_len = z1 - z0 + 1
        crop_py: List[List[List[float]]] = []
        with open(mmap_path, "rb") as fh:
            with mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mv:
                stride_x = ny * nz
                for x in range(x0, x1 + 1):
                    plane: List[List[float]] = []
                    base_x = x * stride_x
                    for y in range(y0, y1 + 1):
                        off_elems = base_x + y * nz + z0
                        byte_start = off_elems * 4
                        byte_end = byte_start + row_len * 4
                        vals = array.array("f")
                        vals.frombytes(mv[byte_start:byte_end])
                        if sys.byteorder != "little":
                            vals.byteswap()
                        plane.append(list(vals))
                    crop_py.append(plane)
        crop_hu = crop_py

    return {
        "crop_hu": crop_hu,
        "crop_bbox_xyz": crop_bbox,
        "crop_shape_xyz": (x1 - x0 + 1, y1 - y0 + 1, z1 - z0 + 1),
        "crop_affine_4x4": crop_affine,
        "spacing_mm": native_ref.spacing_mm,
        "series_uid": native_ref.series_uid,
    }


def cleanup_native_cache(cache_dir_or_ref: Optional[str | Path | NativeVolumeRef]) -> bool:
    """Safely delete a `native_cache` directory or single memmap+sidecar pair. Returns True if removed."""
    if cache_dir_or_ref is None:
        return False
    if isinstance(cache_dir_or_ref, NativeVolumeRef):
        mp = Path(cache_dir_or_ref.memmap_path)
        removed = False
        if mp.is_file():
            mp.unlink(missing_ok=True)
            removed = True
        meta_path = mp.with_name(mp.name.replace(".f32.mmap", ".f32.meta.json"))
        if meta_path.is_file():
            meta_path.unlink(missing_ok=True)
            removed = True
        return removed
    p = Path(cache_dir_or_ref)
    if p.exists():
        shutil.rmtree(p, ignore_errors=True)
        parent = p.parent
        try:
            if parent.name in {"native_cache", "omnirad_native_cache"} and parent.is_dir() and not any(parent.iterdir()):
                shutil.rmtree(parent, ignore_errors=True)
        except OSError:
            pass
        return not p.exists()
    return False


@contextlib.contextmanager
def managed_native_cache(
    temp_dir: Optional[str | Path] = None,
    run_tag: Optional[str] = None,
    profile: str = "colab_t4",
    keep_native_cache: bool = False,
) -> Iterator[Path]:
    """
    Context manager guaranteeing `native_cache/` cleanup in `try...finally` on crashes and
    normal exits. Always cleans on `colab_t4`; honors `keep_native_cache=True` on non-`colab_t4`
    profiles (e.g., `hospital_24gb`).
    """
    cache_dir = resolve_native_cache_dir(temp_dir=temp_dir, run_tag=run_tag)
    prof_norm = str(profile or "colab_t4").strip().lower()
    must_cleanup = (prof_norm == "colab_t4") or (not bool(keep_native_cache))
    try:
        yield cache_dir
    finally:
        if must_cleanup:
            cleanup_native_cache(cache_dir)


@dataclass(frozen=True)
class KeySlicePaths:
    """Saved file paths for orthogonal 2D CT slices and the 3-plane montage."""

    slice_indices_xyz: Tuple[int, int, int]
    axial_png: str
    coronal_png: str
    sagittal_png: str
    montage_png: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


# -----------------------------------------------------------------------------
# Validation & Header Extraction Helpers
# -----------------------------------------------------------------------------

def validate_spacing_mm(spacing: Tuple[float, float, float], label: str = "voxel") -> Tuple[float, float, float]:
    """
    Ensure physical voxel spacing `(dx, dy, dz)` has 3 finite, strictly positive values.
    Raises ValueError immediately if spacing metadata is corrupted or missing.
    """
    if len(spacing) != 3:
        raise ValueError(f"Expected 3D {label} spacing (dx, dy, dz), got {len(spacing)} values: {spacing}")

    cleaned: List[float] = []
    for axis_idx, val in enumerate(spacing):
        fval = float(val)
        if not math.isfinite(fval) or fval <= 0.0:
            raise ValueError(
                f"Invalid {label} spacing on axis {axis_idx}: {val!r}. "
                "All physical voxel dimensions must be finite positive numbers (mm)."
            )
        cleaned.append(fval)
    return (cleaned[0], cleaned[1], cleaned[2])


def spacing_from_affine(affine: Any) -> Tuple[float, float, float]:
    """
    Compute exact physical voxel spacing `(dx, dy, dz)` in mm from a 4x4 affine matrix.
    Each column norm of the upper-left 3x3 rotation/scaling submatrix equals the
    physical spacing along that array axis.
    """
    import numpy as np

    aff = np.asarray(affine, dtype=np.float64)
    if aff.shape != (4, 4):
        raise ValueError(f"Expected a (4, 4) affine matrix, got shape {aff.shape}.")

    norms = np.linalg.norm(aff[:3, :3], axis=0)
    return validate_spacing_mm((float(norms[0]), float(norms[1]), float(norms[2])), label="affine")


def _detect_input_format(input_path: Path) -> str:
    """Determine whether `input_path` is a NIfTI file or a DICOM series directory."""
    if not input_path.exists():
        raise FileNotFoundError(f"Input medical scan path does not exist: {input_path}")

    if input_path.is_dir():
        return "dicom_series"

    name_lower = input_path.name.lower()
    if name_lower.endswith(".nii.gz") or name_lower.endswith(".nii"):
        return "nifti"

    raise ValueError(
        f"Unsupported input format for '{input_path}'. "
        "Provide a 3D NIfTI file (.nii / .nii.gz) or a directory containing a DICOM series."
    )


def _extract_dicom_header_info(dicom_dir: Path) -> Dict[str, Optional[str]]:
    """
    Read real DICOM tags (Modality, StudyDescription, SeriesDescription, PatientID)
    from the first valid DICOM slice in `dicom_dir` using pydicom.
    """
    try:
        import pydicom
    except ImportError as exc:
        raise ImportError(
            "pydicom is required to inspect DICOM metadata. Install it with `pip install pydicom`."
        ) from exc

    candidate_files = sorted(p for p in dicom_dir.iterdir() if p.is_file())
    if not candidate_files:
        raise FileNotFoundError(f"DICOM directory is empty: {dicom_dir}")

    first_ds = None
    for file_path in candidate_files:
        try:
            ds = pydicom.dcmread(str(file_path), stop_before_pixels=True, force=False)
            if hasattr(ds, "SOPClassUID") or hasattr(ds, "Modality"):
                first_ds = ds
                break
        except Exception:
            continue

    if first_ds is None:
        raise ValueError(
            f"No readable DICOM files were found in directory: {dicom_dir}. "
            "Verify the folder contains standard `.dcm` slices."
        )

    def _safe_tag(tag_name: str) -> Optional[str]:
        val = getattr(first_ds, tag_name, None)
        return str(val).strip() if val is not None and str(val).strip() else None

    return {
        "modality": _safe_tag("Modality") or "UNKNOWN",
        "patient_id": _safe_tag("PatientID"),
        "study_description": _safe_tag("StudyDescription"),
        "series_description": _safe_tag("SeriesDescription"),
    }


def decode_nifti_header_text(raw_val: Any) -> Optional[str]:
    """
    Decode NIfTI header text fields (`bytes`, `bytearray`, `memoryview`, `np.bytes_`,
    or accidental `np.bytes_(b'...')` string reprs) cleanly to plain UTF-8 strings.
    """
    if raw_val is None:
        return None
    if hasattr(raw_val, "item") and not isinstance(raw_val, (bytes, bytearray, str)):
        try:
            raw_val = raw_val.item()
        except Exception:
            pass
    if isinstance(raw_val, memoryview):
        raw_val = bytes(raw_val)
    if isinstance(raw_val, (bytes, bytearray)):
        text = bytes(raw_val).decode("utf-8", errors="ignore").strip("\x00 ").strip()
        return text or None
    if hasattr(raw_val, "tobytes"):
        try:
            text = raw_val.tobytes().decode("utf-8", errors="ignore").strip("\x00 ").strip()
            return text or None
        except Exception:
            pass

    text = str(raw_val).strip("\x00 ").strip()
    if text.startswith("np.bytes_(") and text.endswith(")"):
        inner = text[len("np.bytes_(") : -1].strip()
        if (inner.startswith("b'") and inner.endswith("'")) or (
            inner.startswith('b"') and inner.endswith('"')
        ):
            text = inner[2:-1]
    elif (text.startswith("b'") and text.endswith("'")) or (
        text.startswith('b"') and text.endswith('"')
    ):
        text = text[2:-1]
    text = text.replace("\\x00", "").strip("\x00 ").strip()
    return text or None


def _extract_nifti_header_info(nifti_path: Path) -> Dict[str, Optional[str]]:
    """
    Validate a NIfTI file directly with nibabel and inspect its header description.
    """
    try:
        import nibabel as nib
    except ImportError as exc:
        raise ImportError(
            "nibabel is required to load NIfTI files. Install it with `pip install nibabel`."
        ) from exc

    img = nib.load(str(nifti_path))
    if len(img.shape) < 3:
        raise ValueError(
            f"Expected a 3D NIfTI volume, but '{nifti_path.name}' has shape {img.shape}."
        )
    zooms = img.header.get_zooms()[:3]
    validate_spacing_mm((float(zooms[0]), float(zooms[1]), float(zooms[2])), label="NIfTI header")

    descrip = decode_nifti_header_text(img.header.get("descrip", b""))

    return {
        "modality": "CT",
        "patient_id": None,
        "study_description": descrip,
        "series_description": nifti_path.name,
    }


# -----------------------------------------------------------------------------
# Main MONAI Ingestion & Preprocessing Pipeline
# -----------------------------------------------------------------------------

def load_and_preprocess_ct(
    input_path: str | Path,
    window_preset: str = "soft_tissue",
    custom_hu_range: Optional[Tuple[float, float]] = None,
    target_spacing_mm: Optional[Tuple[float, float, float]] = None,
    target_orientation: str = "RAS",
    anonymize_dicom: bool = False,
    working_nifti_dir: Optional[str | Path] = None,
    preserve_native_memmap: bool = False,
    native_cache_dir: Optional[str | Path] = None,
    series_uid: str = "primary",
    contrast_phase: str = "indeterminate",
) -> PreprocessedStudy:
    """
    Load a 3D CT scan (NIfTI or DICOM directory), reorient it to canonical orientation,
    optionally resample spacing, and apply clinical HU windowing normalized to [0.0, 1.0].
    When `input_path` is a DICOM series directory, validates slice sorting, HU rescale,
    and uniform slice thickness via `pipeline/dicom_ingest.py` (with optional PHI stripping).
    """
    try:
        import numpy as np
        from monai.transforms import (
            Compose,
            EnsureChannelFirst,
            LoadImage,
            Orientation,
            ScaleIntensityRanged,
            Spacing,
        )
    except ImportError as exc:
        raise ImportError(
            f"Missing required dependency for preprocessing ({exc}). "
            "Install MONAI and imaging dependencies: `pip install monai[nibabel,pydicom,skimage]`."
        ) from exc

    resolved_path = Path(input_path).expanduser().resolve()
    input_format = _detect_input_format(resolved_path)

    if custom_hu_range is not None:
        min_hu, max_hu = float(custom_hu_range[0]), float(custom_hu_range[1])
        if min_hu >= max_hu:
            raise ValueError(f"custom_hu_range must satisfy min_hu < max_hu, got {custom_hu_range}")
        preset_label = f"custom({min_hu:.0f},{max_hu:.0f})"
    else:
        if window_preset not in CT_WINDOW_PRESETS:
            valid = ", ".join(sorted(CT_WINDOW_PRESETS.keys()))
            raise ValueError(f"Unknown window_preset '{window_preset}'. Valid presets: {valid}")
        preset = CT_WINDOW_PRESETS[window_preset]
        min_hu, max_hu = preset.min_hu, preset.max_hu
        preset_label = preset.name

    load_target_path = resolved_path
    if input_format == "dicom_series":
        from pipeline.dicom_ingest import ingest_dicom_series

        out_nifti = (
            Path(working_nifti_dir).expanduser().resolve() / f"{resolved_path.name}_ingested.nii.gz"
            if working_nifti_dir
            else None
        )
        nifti_path, dicom_info = ingest_dicom_series(
            dicom_dir=resolved_path,
            output_nifti_path=out_nifti,
            anonymize=anonymize_dicom,
        )
        header_info = {
            "modality": dicom_info.modality,
            "patient_id": dicom_info.patient_id,
            "study_description": dicom_info.study_description,
            "series_description": dicom_info.series_description,
        }
        load_target_path = nifti_path
        reader = "NibabelReader"
    else:
        header_info = _extract_nifti_header_info(resolved_path)
        reader = "NibabelReader"

    loader = LoadImage(reader=reader, image_only=False, ensure_channel_first=False)
    raw_tensor, raw_meta = loader(str(load_target_path))

    raw_array = np.asarray(raw_tensor)
    if raw_array.ndim == 4 and raw_array.shape[-1] == 1:
        raw_array = raw_array[..., 0]
    if raw_array.ndim != 3:
        raise ValueError(
            f"Expected a 3D volumetric scan, got array with shape {raw_array.shape} "
            f"from '{resolved_path}'."
        )

    original_shape = (int(raw_array.shape[0]), int(raw_array.shape[1]), int(raw_array.shape[2]))
    raw_affine = getattr(raw_tensor, "affine", None)
    if raw_affine is None:
        raw_affine = raw_meta.get("affine") if isinstance(raw_meta, dict) else None
    if raw_affine is None:
        raise ValueError(
            f"Could not extract a 4x4 spatial affine matrix from '{resolved_path}'. "
            "Cannot compute physical millimeter measurements without a valid affine."
        )
    original_spacing_mm = spacing_from_affine(raw_affine)

    transform_steps: List[Any] = [
        EnsureChannelFirst(channel_dim="no_channel"),
        Orientation(axcodes=target_orientation),
    ]

    if target_spacing_mm is not None:
        validated_target = validate_spacing_mm(target_spacing_mm, label="target")
        transform_steps.append(Spacing(pixdim=validated_target, mode="bilinear"))

    spatial_pipeline = Compose(transform_steps)
    oriented_tensor = spatial_pipeline(raw_tensor)

    volume_hu_3d = np.asarray(oriented_tensor, dtype=np.float32)
    if volume_hu_3d.ndim == 4 and volume_hu_3d.shape[0] == 1:
        volume_hu_3d = volume_hu_3d[0]

    intensity_scaler = ScaleIntensityRanged(
        keys=["image"],
        a_min=min_hu,
        a_max=max_hu,
        b_min=0.0,
        b_max=1.0,
        clip=True,
    )
    scaled_dict = intensity_scaler({"image": oriented_tensor})
    scaled_tensor = scaled_dict["image"]

    final_affine_raw = getattr(scaled_tensor, "affine", None)
    if final_affine_raw is None:
        raise ValueError("MONAI transform output lost affine metadata; refusing to fabricate spacing.")
    final_affine = np.asarray(final_affine_raw, dtype=np.float64)
    final_spacing_mm = spacing_from_affine(final_affine)

    volume_3d = np.asarray(scaled_tensor, dtype=np.float32)
    if volume_3d.ndim == 4 and volume_3d.shape[0] == 1:
        volume_3d = volume_3d[0]
    if volume_3d.ndim != 3:
        raise ValueError(f"Preprocessed volume must be 3D, got shape {volume_3d.shape}.")

    preprocessed_shape = (int(volume_3d.shape[0]), int(volume_3d.shape[1]), int(volume_3d.shape[2]))

    metadata = StudyMetadata(
        input_path=str(load_target_path),
        input_format=input_format,
        modality=header_info["modality"] or "UNKNOWN",
        original_shape=original_shape,
        preprocessed_shape=preprocessed_shape,
        original_spacing_mm=original_spacing_mm,
        preprocessed_spacing_mm=final_spacing_mm,
        target_orientation=target_orientation,
        affine=final_affine.tolist(),
        window_preset=preset_label,
        window_hu_range=(min_hu, max_hu),
        patient_id=header_info["patient_id"],
        study_description=header_info["study_description"],
        series_description=header_info["series_description"],
    )

    native_ref: Optional[NativeVolumeRef] = None
    if preserve_native_memmap and native_cache_dir is not None:
        native_ref = write_native_hu_memmap(
            volume_hu=volume_hu_3d,
            spacing_mm=final_spacing_mm,
            affine_4x4=final_affine.tolist(),
            cache_dir=native_cache_dir,
            series_uid=series_uid,
            contrast_phase=contrast_phase,
            nifti_path=load_target_path,
            orientation_axcodes=target_orientation,
        )

    return PreprocessedStudy(
        volume_normalized=volume_3d,
        affine=final_affine,
        spacing_mm=final_spacing_mm,
        metadata=metadata,
        volume_hu=volume_hu_3d,
        native_volume_ref=native_ref,
    )


def render_key_slices(
    study: PreprocessedStudy,
    output_dir: str | Path,
    focus_voxel_xyz: Optional[Tuple[float, float, float]] = None,
    binary_mask: Optional[Any] = None,
    panel_size: int = 384,
) -> KeySlicePaths:
    """
    Render real axial, coronal, and sagittal PNG slices from the preprocessed `[0, 1]`
    3D RAS volume, plus a 3-panel `key_slices.png` montage (with optional red contour
    outline on the montage only; individual plane PNGs stay clean grayscale for VLM input).

    Args:
        study: PreprocessedStudy from `load_and_preprocess_ct`.
        output_dir: Directory where `axial_slice.png`, `coronal_slice.png`,
            `sagittal_slice.png`, and `key_slices.png` will be written.
        focus_voxel_xyz: Optional `(cx, cy, cz)` voxel coordinate (e.g., mask centroid).
            Defaults to the volume center `(X//2, Y//2, Z//2)`.
        binary_mask: Optional 3D binary mask `(X, Y, Z)` used only to draw a thin contour
            on `key_slices.png` for human/UI inspection.
        panel_size: Target display height/width in pixels for each rendered plane.
    """
    try:
        import numpy as np
        from PIL import Image
        from scipy import ndimage
    except ImportError as exc:
        raise ImportError(
            "numpy, scipy, and Pillow (`PIL`) are required to render key CT slice PNGs."
        ) from exc

    vol = np.asarray(study.volume_normalized, dtype=np.float32)
    if vol.ndim != 3:
        raise ValueError(f"Expected 3D volume for slice rendering, got shape {vol.shape}.")

    nx, ny, nz = vol.shape
    if focus_voxel_xyz is not None:
        ix = int(min(max(round(focus_voxel_xyz[0]), 0), nx - 1))
        iy = int(min(max(round(focus_voxel_xyz[1]), 0), ny - 1))
        iz = int(min(max(round(focus_voxel_xyz[2]), 0), nz - 1))
    else:
        ix, iy, iz = nx // 2, ny // 2, nz // 2

    out_path = Path(output_dir).expanduser().resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    # Extract RAS planes and rotate 90 deg counter-clockwise so Superior/Anterior is up
    axial_2d = np.rot90(vol[:, :, iz])       # (Y, X)
    coronal_2d = np.rot90(vol[:, iy, :])     # (Z, X)
    sagittal_2d = np.rot90(vol[ix, :, :])    # (Z, Y)

    mask_arr = (np.asarray(binary_mask) > 0) if binary_mask is not None else None
    mask_planes = (
        [
            np.rot90(mask_arr[:, :, iz]),
            np.rot90(mask_arr[:, iy, :]),
            np.rot90(mask_arr[ix, :, :]),
        ]
        if mask_arr is not None and mask_arr.shape == vol.shape
        else [None, None, None]
    )

    def _to_rgb_panel(slice_2d: Any, mask_2d: Optional[Any], draw_contour: bool) -> Any:
        gray_u8 = np.clip(np.round(slice_2d * 255.0), 0, 255).astype(np.uint8)
        pil_gray = Image.fromarray(gray_u8, mode="L").resize(
            (panel_size, panel_size), resample=Image.Resampling.BILINEAR
        )
        rgb = np.stack([np.asarray(pil_gray)] * 3, axis=-1)

        if draw_contour and mask_2d is not None and mask_2d.any():
            m_pil = Image.fromarray((mask_2d.astype(np.uint8) * 255), mode="L").resize(
                (panel_size, panel_size), resample=Image.Resampling.NEAREST
            )
            m_bool = np.asarray(m_pil) > 0
            contour = m_bool ^ ndimage.binary_erosion(m_bool, iterations=2, border_value=0)
            rgb[contour, 0] = 255
            rgb[contour, 1] = 60
            rgb[contour, 2] = 60
        return Image.fromarray(rgb, mode="RGB")

    axial_path = out_path / "axial_slice.png"
    coronal_path = out_path / "coronal_slice.png"
    sagittal_path = out_path / "sagittal_slice.png"
    montage_path = out_path / "key_slices.png"

    # Clean un-annotated RGB PNGs for MedGemma 1.5 4B multimodal input
    _to_rgb_panel(axial_2d, None, draw_contour=False).save(axial_path)
    _to_rgb_panel(coronal_2d, None, draw_contour=False).save(coronal_path)
    _to_rgb_panel(sagittal_2d, None, draw_contour=False).save(sagittal_path)

    # Combined 3-panel montage (with red mask contour when mask is provided)
    panels = [
        _to_rgb_panel(axial_2d, mask_planes[0], draw_contour=True),
        _to_rgb_panel(coronal_2d, mask_planes[1], draw_contour=True),
        _to_rgb_panel(sagittal_2d, mask_planes[2], draw_contour=True),
    ]
    gap = 8
    montage = Image.new("RGB", (panel_size * 3 + gap * 2, panel_size), color=(15, 18, 24))
    for idx, panel in enumerate(panels):
        montage.paste(panel, (idx * (panel_size + gap), 0))
    montage.save(montage_path)

    return KeySlicePaths(
        slice_indices_xyz=(ix, iy, iz),
        axial_png=str(axial_path),
        coronal_png=str(coronal_path),
        sagittal_png=str(sagittal_path),
        montage_png=str(montage_path),
    )


def save_preprocessed_outputs(study: PreprocessedStudy, output_dir: str | Path, stem: str) -> Tuple[Path, Path]:
    """
    Save the normalized 3D volume as a `.nii.gz` file (preserving exact affine)
    and its extracted metadata as a `.json` file.
    """
    try:
        import nibabel as nib
        import numpy as np
    except ImportError as exc:
        raise ImportError(
            "nibabel and numpy are required to save preprocessed NIfTI files."
        ) from exc

    out_path = Path(output_dir).expanduser().resolve()
    out_path.mkdir(parents=True, exist_ok=True)

    nifti_path = out_path / f"{stem}_preprocessed_{study.metadata.window_preset}.nii.gz"
    meta_path = out_path / f"{stem}_metadata.json"

    nifti_img = nib.Nifti1Image(
        np.asarray(study.volume_normalized, dtype=np.float32),
        np.asarray(study.affine, dtype=np.float64),
    )
    nib.save(nifti_img, str(nifti_path))
    meta_path.write_text(json.dumps(study.metadata.to_dict(), indent=2), encoding="utf-8")

    return nifti_path, meta_path


# -----------------------------------------------------------------------------
# Command-Line Interface
# -----------------------------------------------------------------------------

def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Load and preprocess a 3D CT scan (NIfTI or DICOM directory) using MONAI."
    )
    parser.add_argument(
        "--input",
        required=True,
        help="Path to input .nii/.nii.gz file or DICOM series directory.",
    )
    parser.add_argument(
        "--window",
        default="soft_tissue",
        choices=sorted(CT_WINDOW_PRESETS.keys()),
        help="Clinical CT HU windowing preset (default: soft_tissue).",
    )
    parser.add_argument(
        "--spacing",
        nargs=3,
        type=float,
        metavar=("DX", "DY", "DZ"),
        default=None,
        help="Optional target voxel spacing in mm (omit to keep native scan spacing).",
    )
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Optional output directory to save the normalized .nii.gz, metadata .json, and key slices.",
    )
    parser.add_argument(
        "--anonymize-dicom",
        action="store_true",
        help="Strip patient-identifying PHI tags when ingesting a DICOM directory.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    target_spacing = tuple(args.spacing) if args.spacing is not None else None

    try:
        study = load_and_preprocess_ct(
            input_path=args.input,
            window_preset=args.window,
            target_spacing_mm=target_spacing,
            anonymize_dicom=args.anonymize_dicom,
            working_nifti_dir=args.output_dir,
        )
    except Exception as exc:
        print(f"[ERROR] Ingestion/preprocessing failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1

    print(json.dumps(study.metadata.to_dict(), indent=2))

    if args.output_dir:
        stem = Path(args.input).name.replace(".nii.gz", "").replace(".nii", "")
        nifti_path, meta_path = save_preprocessed_outputs(study, args.output_dir, stem=stem)
        slices = render_key_slices(study, args.output_dir)
        print(f"Saved preprocessed volume : {nifti_path}")
        print(f"Saved study metadata      : {meta_path}")
        print(f"Saved key slices montage  : {slices.montage_png}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
