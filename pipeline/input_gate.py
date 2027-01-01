"""
Hard Pre-Inference Out-of-Distribution (OOD) Input Validation Gate (`pipeline/input_gate.py`, v3.1).

Mandatory gate executed BEFORE any neural network loads onto GPU:
  - Enforces Modality == 'CT'
  - Rejects Scouts / Topograms / Localizers / Dose Reports / Patient Protocols / < 20 slices
  - Rejects non-axial reformats (`Coronal`, `Sagittal`) when full 3D axial volume is required
  - Rejects excessive slice thickness (`> 5.0 mm`) or invalid/non-positive spacing
  - Module 1 (`head_ich`, Adult Non-Contrast Head CT Triage):
      * Rejects bone/sharp kernels (`Hr60`, `Br60`, `H70`, `Bone`, etc.)
      * Rejects post-contrast Head CT (`ContrastBolusAgent` / CTA / >120 HU vascular sinus attenuation)
      * Flags pediatric patient age (`PatientAge < 18Y`) as OOD for adult ICH model
      * Rejects explicit non-head body-part scans (chest/abdomen/pelvis/extremity)
  - Module 2 (`abdomen`, Abdominal CT Quantitative Copilot):
      * Rejects explicit pure head/extremity scans
      * Auto-detects CT contrast phase (`non_contrast`, `arterial`, `portal_venous`, `delayed`)

Emits `status = "REJECTED_OOD"` with machine-readable `ood_reasons` and a clean non-diagnostic notice
whenever any gate rule fails.
"""

from __future__ import annotations

import math
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pipeline.multi_series_engine import classify_series_contrast_phase
from pipeline.schemas import UnableToAssessFlag


SHARP_BONE_KERNEL_PATTERNS = (
    "hr60",
    "hr68",
    "hr70",
    "br60",
    "br64",
    "br69",
    "h60",
    "h70",
    "b60",
    "b70",
    "b80",
    "bone",
    "osteo",
    "sharp",
    "ultra",
    "edge",
)

BRAIN_SOFT_KERNEL_PATTERNS = (
    "hr40",
    "hr36",
    "br40",
    "br36",
    "h30",
    "h31",
    "h40",
    "j40",
    "fc26",
    "fc21",
    "fc64",
    "standard",
    "soft",
    "brain",
    "smooth",
)

NON_DIAGNOSTIC_SERIES_PATTERNS = (
    "topogram",
    "scout",
    "localizer",
    "dose report",
    "dose_info",
    "dose info",
    "patient protocol",
    "protocol",
    "processed summary",
    "save screen",
    "screensave",
    "secondary",
)

CONTRAST_SERIES_PATTERNS = (
    "post-contrast",
    "post contrast",
    "cect",
    "c+",
    "cta",
    "angiogram",
    "angio",
    "venogram",
    "perfusion",
    "with contrast",
    "bolus",
)


@dataclass(frozen=True)
class OODGateResult:
    """Structured pre-inference OOD validation gate output."""

    passed: bool
    status: str  # "PASSED" or "REJECTED_OOD"
    module: str
    ood_reasons: List[str]
    warnings: List[str]
    detected_contrast_phase: Optional[str]
    metadata_snapshot: Dict[str, Any]
    non_diagnostic_notice: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _parse_patient_age_years(raw_age: Optional[str]) -> Optional[float]:
    if not raw_age:
        return None
    s = str(raw_age).strip().upper()
    m = re.match(r"^(\d+(?:\.\d+)?)\s*([YMWD]?)$", s)
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2) or "Y"
    if unit == "Y":
        return val
    if unit == "M":
        return val / 12.0
    if unit == "W":
        return val / 52.14
    if unit == "D":
        return val / 365.25
    return val


def _infer_plane(orientation: Optional[Sequence[float]], desc: str) -> str:
    if orientation and len(orientation) >= 6:
        try:
            r = [float(x) for x in orientation[:3]]
            c = [float(x) for x in orientation[3:6]]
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
    d = f" {desc.lower()} "
    if " cor " in d or d.strip().startswith("cor") or "coronal" in d:
        return "coronal"
    if " sag " in d or d.strip().startswith("sag") or "sagittal" in d:
        return "sagittal"
    return "axial"


def _sample_intracranial_vascular_hu_ratio(volume_hu: Any) -> Optional[float]:
    """
    Estimate percentage of intracranial soft/vascular tissue voxels [-20, 300 HU] exceeding
    120 HU (indicative of iodinated IV contrast in dural sinuses / circle of Willis).
    Works on both NumPy 3D arrays and pure-Python nested 3D lists.
    """
    if volume_hu is None:
        return None
    try:
        import numpy as np

        arr = np.asarray(volume_hu, dtype=np.float32)
        soft_mask = (arr >= -20.0) & (arr <= 300.0)
        tot = int(soft_mask.sum())
        if tot == 0:
            return 0.0
        hi_mask = soft_mask & (arr > 120.0)
        return round((int(hi_mask.sum()) / float(tot)) * 100.0, 2)
    except ImportError:
        tot = 0
        hi = 0
        for plane in volume_hu:
            for row in plane:
                for val in row:
                    fv = float(val)
                    if -20.0 <= fv <= 300.0:
                        tot += 1
                        if fv > 120.0:
                            hi += 1
        return round((hi / float(tot)) * 100.0, 2) if tot > 0 else 0.0


def extract_dicom_gate_metadata(input_path: str | Path) -> Dict[str, Any]:
    """Extract lightweight metadata for OOD validation from a DICOM dir or NIfTI file."""
    p = Path(input_path).expanduser().resolve()
    if p.is_file() and (p.name.endswith(".nii") or p.name.endswith(".nii.gz")):
        meta: Dict[str, Any] = {
            "Modality": "CT",
            "SeriesDescription": p.name,
            "input_format": "nifti",
            "slice_count": None,
        }
        try:
            import nibabel as nib

            img = nib.load(str(p))
            shape = img.shape
            zooms = img.header.get_zooms()
            meta["slice_count"] = int(shape[2]) if len(shape) >= 3 else 1
            meta["SliceThickness"] = float(zooms[2]) if len(zooms) >= 3 else None
            meta["PixelSpacing"] = [float(zooms[0]), float(zooms[1])] if len(zooms) >= 2 else None
        except Exception:
            pass
        return meta

    if p.is_dir():
        dcm_files = sorted(f for f in p.iterdir() if f.is_file() and (f.suffix.lower() == ".dcm" or not f.suffix))
        if not dcm_files:
            return {"Modality": "UNKNOWN", "slice_count": 0, "SeriesDescription": p.name}
        try:
            import pydicom

            ds = pydicom.dcmread(str(dcm_files[0]), stop_before_pixels=True)
            img_type = getattr(ds, "ImageType", [])
            img_type_str = "\\".join(str(x) for x in img_type) if isinstance(img_type, (list, tuple)) else str(img_type)
            iop = getattr(ds, "ImageOrientationPatient", None)
            px = getattr(ds, "PixelSpacing", None)
            thick = getattr(ds, "SliceThickness", None)
            return {
                "Modality": str(getattr(ds, "Modality", "UNKNOWN")).strip().upper(),
                "BodyPartExamined": str(getattr(ds, "BodyPartExamined", "") or "").strip(),
                "SeriesDescription": str(getattr(ds, "SeriesDescription", "") or "").strip(),
                "ConvolutionKernel": str(getattr(ds, "ConvolutionKernel", "") or "").strip(),
                "ImageType": img_type_str,
                "SliceThickness": float(thick) if thick is not None else None,
                "PixelSpacing": [float(x) for x in px] if px is not None and len(px) >= 2 else None,
                "ImageOrientationPatient": [float(x) for x in iop] if iop is not None and len(iop) >= 6 else None,
                "ContrastBolusAgent": str(getattr(ds, "ContrastBolusAgent", "") or "").strip(),
                "PatientAge": str(getattr(ds, "PatientAge", "") or "").strip(),
                "StudyDate": str(getattr(ds, "StudyDate", "") or "").strip(),
                "StudyInstanceUID": str(getattr(ds, "StudyInstanceUID", "") or "").strip(),
                "SeriesInstanceUID": str(getattr(ds, "SeriesInstanceUID", "") or "").strip(),
                "slice_count": len(dcm_files),
            }
        except Exception as exc:
            return {"Modality": "UNKNOWN", "slice_count": len(dcm_files), "read_error": str(exc)}

    return {"Modality": "UNKNOWN", "slice_count": 0, "SeriesDescription": str(p)}


def validate_study_input(
    module: str,
    dicom_metadata: Dict[str, Any],
    volume_hu: Optional[Any] = None,
    spacing_mm: Optional[Tuple[float, float, float]] = None,
    min_slices: int = 20,
) -> OODGateResult:
    """
    Mandatory pre-inference Out-of-Distribution (OOD) validation gate executed BEFORE any model loads.
    """
    mod_clean = str(module or "head_ich").strip().lower()
    if mod_clean not in {"head_ich", "abdomen", "cap"}:
        raise ValueError(f"Unsupported module '{module}' in OOD input gate. Expected 'head_ich', 'abdomen', or 'cap'.")

    meta = dict(dicom_metadata or {})
    ood_reasons: List[str] = []
    warnings: List[str] = []

    modality = str(meta.get("Modality") or meta.get("modality") or "").strip().upper()
    desc = str(meta.get("SeriesDescription") or meta.get("series_description") or "").strip()
    body_part = str(meta.get("BodyPartExamined") or meta.get("body_part_examined") or "").strip()
    kernel = str(meta.get("ConvolutionKernel") or meta.get("convolution_kernel") or "").strip()
    img_type = str(meta.get("ImageType") or meta.get("image_type") or "").strip()
    contrast_agent = str(meta.get("ContrastBolusAgent") or meta.get("contrast_bolus_agent") or "").strip()
    slice_count = meta.get("slice_count")
    if slice_count is None and volume_hu is not None:
        slice_count = int(volume_hu.shape[2]) if hasattr(volume_hu, "shape") else (len(volume_hu[0][0]) if volume_hu and volume_hu[0] else 0)
    thickness = meta.get("SliceThickness") or meta.get("slice_thickness_mm")
    if thickness is None and spacing_mm is not None and len(spacing_mm) >= 3:
        thickness = float(spacing_mm[2])

    # 1. Universal Modality Check
    if modality != "CT":
        ood_reasons.append(f"Unsupported Modality='{modality or 'MISSING'}'; strictly CT is accepted.")

    # 2. Non-Diagnostic Scout / Topogram / Dose Report / Protocol Check
    desc_l = desc.lower()
    img_type_l = img_type.lower()
    if any(pat in desc_l or pat in img_type_l for pat in NON_DIAGNOSTIC_SERIES_PATTERNS):
        ood_reasons.append(f"Non-diagnostic series rejected ('{desc or img_type}').")
    elif "localizer" in img_type_l:
        ood_reasons.append("Scout/localizer ImageType rejected.")

    # 3. Minimum Slice Count & Axial Plane Check
    if slice_count is not None and int(slice_count) < min_slices:
        ood_reasons.append(f"Insufficient 3D CT coverage: slice_count={slice_count} (< {min_slices} required).")

    plane = _infer_plane(meta.get("ImageOrientationPatient"), desc)
    if plane != "axial":
        ood_reasons.append(f"Non-axial reconstruction rejected ('{plane}'); full axial 3D volume required.")

    # 4. Voxel Spacing & Slice Thickness Check
    if spacing_mm is not None:
        if len(spacing_mm) != 3 or any((not math.isfinite(float(v)) or float(v) <= 0.0) for v in spacing_mm):
            ood_reasons.append(f"Invalid non-positive voxel spacing: {spacing_mm}.")
    if thickness is not None:
        tf = float(thickness)
        if not math.isfinite(tf) or tf <= 0.0:
            ood_reasons.append(f"Invalid SliceThickness={thickness}.")
        elif tf > 5.0:
            ood_reasons.append(f"Excessive slice thickness {tf:.2f} mm (> 5.0 mm OOD cutoff).")

    # 5. Module-Specific Checks
    detected_phase: Optional[str] = None

    if mod_clean == "head_ich":
        # Anatomy FOV check
        fov_txt = f"{body_part} {desc}".lower()
        if any(bad_part in fov_txt for bad_part in ("abdomen", "pelvis", "chest", "thorax", "lumbar", "femur", "knee")):
            ood_reasons.append(f"Anatomical FOV mismatch for Head ICH module: '{body_part or desc}'.")

        # Reconstruction Kernel check
        kl = kernel.lower()
        if kl and any(bk in kl for bk in SHARP_BONE_KERNEL_PATTERNS):
            ood_reasons.append(
                f"Sharp bone reconstruction kernel '{kernel}' rejected for soft-tissue ICH evaluation; "
                "use a standard brain kernel (e.g., Hr40/Br40/H30/Standard)."
            )
        elif kl and not any(sk in kl for sk in BRAIN_SOFT_KERNEL_PATTERNS):
            warnings.append(f"Unrecognized kernel '{kernel}'; confirm soft-tissue brain reconstruction before clinical use.")

        # Non-contrast verification (DICOM tags + dural sinus HU)
        has_agent = bool(contrast_agent) and contrast_agent.lower() not in {"none", "no", "na", "null"}
        sinus_hu = meta.get("vessel_or_sinus_hu")
        hi_ratio = _sample_intracranial_vascular_hu_ratio(volume_hu)
        if has_agent:
            ood_reasons.append(f"Post-contrast head CT rejected (ContrastBolusAgent='{contrast_agent}'); Module 1 requires NCCT.")
        elif any(pat in desc_l for pat in CONTRAST_SERIES_PATTERNS):
            ood_reasons.append(f"Contrast-enhanced head CT series description rejected ('{desc}'); Module 1 requires NCCT.")
        elif sinus_hu is not None and float(sinus_hu) > 120.0:
            ood_reasons.append(f"Post-contrast head CT suspected (dural sinus/vessel {float(sinus_hu):.1f} HU > 120 HU).")
        elif hi_ratio is not None and hi_ratio > 2.5:
            ood_reasons.append(
                f"Post-contrast intravascular/dural attenuation suspected ({hi_ratio:.1f}% soft voxels > 120 HU)."
            )
        detected_phase = "non_contrast"

        # Adult age gate (>= 18Y)
        age_yr = _parse_patient_age_years(meta.get("PatientAge"))
        if age_yr is not None and age_yr < 18.0:
            ood_reasons.append(f"Pediatric patient age ({age_yr:.1f}Y < 18Y) is OOD for Adult Head ICH triage model.")

    else:
        # Module 2: Abdomen CT
        fov_txt = f"{body_part} {desc}".lower()
        if body_part and any(bad in fov_txt for bad in ("brain", "head", "skull", "extremity", "wrist", "ankle")) and not any(ok in fov_txt for ok in ("abdomen", "body", "chest", "thorax", "cap")):
            ood_reasons.append(f"Anatomical FOV mismatch for Abdomen CT module: '{body_part or desc}'.")

        phase_info = classify_series_contrast_phase(
            series_description=desc,
            contrast_bolus_agent=contrast_agent,
            aorta_hu=meta.get("aorta_hu"),
            ivc_hu=meta.get("ivc_hu"),
            portal_vein_hu=meta.get("portal_vein_hu"),
        )
        detected_phase = phase_info["phase"]

    passed = len(ood_reasons) == 0
    notice = (
        None
        if passed
        else (
            "NON-DIAGNOSTIC OOD INPUT NOTICE: Study failed pre-inference clinical input validation "
            f"for module '{mod_clean}'. Automated model inference was aborted. Reasons: {'; '.join(ood_reasons)}"
        )
    )
    return OODGateResult(
        passed=passed,
        status="PASSED" if passed else "REJECTED_OOD",
        module=mod_clean,
        ood_reasons=ood_reasons,
        warnings=warnings,
        detected_contrast_phase=detected_phase,
        metadata_snapshot={
            "Modality": modality,
            "BodyPartExamined": body_part,
            "SeriesDescription": desc,
            "ConvolutionKernel": kernel,
            "SliceThickness": thickness,
            "slice_count": slice_count,
            "ContrastBolusAgent": contrast_agent,
            "PatientAge": meta.get("PatientAge"),
            "plane": plane,
        },
        non_diagnostic_notice=notice,
    )


def derive_input_gate_unable_flags(
    ood_result: OODGateResult,
    module: str,
    spacing_mm: Optional[Tuple[float, float, float]] = None,
) -> List[UnableToAssessFlag]:
    """
    Map pre-inference OOD gate metadata/warnings into explicit v4.0 `UnableToAssessFlag` items
    without altering `validate_study_input()`'s legacy return contract.
    """
    mod_clean = str(module or ood_result.module or "head_ich").strip().lower()
    if not ood_result.passed:
        return [
            UnableToAssessFlag(
                region=mod_clean,
                reason_code="OOD_REJECTED",
                detail="; ".join(ood_result.ood_reasons) or "Input failed pre-inference OOD gate.",
                affected_findings=("all_study_findings",),
                mitigation_note="Repeat acquisition or route compatible CT series before clinical review.",
            )
        ]

    flags: List[UnableToAssessFlag] = []
    dz: Optional[float] = None
    if spacing_mm is not None and len(spacing_mm) >= 3:
        try:
            dz = float(spacing_mm[2])
        except (TypeError, ValueError):
            dz = None
    if dz is None:
        raw_thick = (ood_result.metadata_snapshot or {}).get("SliceThickness")
        if raw_thick is not None:
            try:
                dz = float(raw_thick)
            except (TypeError, ValueError):
                dz = None

    if mod_clean in {"cap", "abdomen"} and dz is not None and dz > 3.0:
        flags.append(
            UnableToAssessFlag(
                region="thorax_breast_axilla" if mod_clean == "cap" else "abdomen",
                reason_code="LOW_SLICE_RESOLUTION",
                detail=(
                    f"Native slice thickness {dz:.2f} mm (> 3.0 mm) limits sub-6 mm pulmonary "
                    "micronodule and sub-centimeter node sensitivity."
                ),
                affected_findings=("sub_6mm_pulmonary_nodules", "small_lymph_nodes"),
                mitigation_note="Recommend thin-section (<= 1.5 mm) reconstruction when available.",
            )
        )

    if mod_clean in {"cap", "abdomen"} and ood_result.detected_contrast_phase == "non_contrast":
        flags.append(
            UnableToAssessFlag(
                region="abdomen",
                reason_code="CONTRAST_PHASE_INCOMPATIBLE",
                detail=(
                    "Non-contrast CT acquisition: limited assessment of solid-organ parenchymal "
                    "enhancement and vascular/nodal differentiation (radiodense calculi, lung "
                    "parenchyma, pleural/peritoneal effusions, and osseous structures remain assessable)."
                ),
                affected_findings=(
                    "solid_organ_parenchymal_enhancement",
                    "vascular_patency_and_thrombosis",
                    "vascular_vs_nodal_differentiation",
                ),
                mitigation_note=(
                    "Correlate with multiphase contrast-enhanced CT or MRI when solid-organ "
                    "enhancement or vascular/nodal differentiation is clinically required."
                ),
            )
        )

    return flags


def reconcile_contrast_phase_unable_flags(
    unable_flags: Sequence[Any],
    resolved_contrast_phase: Optional[str],
) -> List[Dict[str, Any]]:
    """
    Remove contradictory `CONTRAST_PHASE_INCOMPATIBLE` flags once HU-based phase inference
    confirms a contrast-enhanced acquisition (`portal_venous`, `arterial`, `venous`, `delayed`).
    Retains the flag when HU phase detection confirms `non_contrast`/`unenhanced`/`plain`
    or remains indeterminate without contrast confirmation.
    """
    phase_l = str(resolved_contrast_phase or "").strip().lower()
    is_non_contrast = any(tok in phase_l for tok in ("non_contrast", "non-contrast", "unenhanced", "plain"))
    is_enhanced = (not is_non_contrast) and any(
        tok in phase_l
        for tok in ("portal", "venous", "arterial", "delayed", "nephrographic", "excretory", "contrast")
    )

    reconciled: List[Dict[str, Any]] = []
    seen_keys = set()
    for item in unable_flags or ():
        d = item.to_dict() if hasattr(item, "to_dict") else (dict(item) if isinstance(item, dict) else {})
        if not d:
            continue
        reason = str(d.get("reason_code") or "").strip().upper()
        region = str(d.get("region") or "").strip().lower()
        if reason == "CONTRAST_PHASE_INCOMPATIBLE" and is_enhanced:
            continue
        dedup_key = (region, reason)
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)
        reconciled.append(d)
    return reconciled
