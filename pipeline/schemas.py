"""
OmniRad SI v4.0 Core Data Contracts & 4x4 Affine Coordinate Bijection (`pipeline/schemas.py`).

Pure-Python stdlib module (zero NumPy/PyTorch import requirements) defining strictly typed,
JSON-serializable contracts shared across dual-resolution ingestion, native-res detectors,
regional VLM verification, calibrated confidence, `UNABLE_TO_ASSESS` propagation,
evidence-linked reporting, clinical context, longitudinal comparison, and feedback telemetry.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Literal, Optional, Sequence, Tuple


AnatomicalRegion = Literal["thorax_breast_axilla", "abdomen", "pelvis_bones", "head_ich"]
VerifierStatus = Literal["VERIFIED_FINDING", "LIKELY_ARTIFACT", "INDETERMINATE", "UNVERIFIED_CANDIDATE", "SKIPPED"]
UnableReasonCode = Literal[
    "OUT_OF_FOV",
    "UNSEGMENTED_ANATOMY",
    "CONTRAST_PHASE_INCOMPATIBLE",
    "MOTION_OR_STREAK_DEGRADED",
    "LOW_SLICE_RESOLUTION",
    "MODEL_WEIGHTS_UNAVAILABLE",
    "OOD_REJECTED",
]
LongitudinalStatus = Literal["NEW", "RESOLVED", "STABLE", "ENLARGING", "REGRESSING", "UNABLE_TO_COMPARE"]
FeedbackDecision = Literal["ACCEPT", "EDIT", "REJECT"]

VALID_ANATOMICAL_REGIONS = frozenset({"thorax_breast_axilla", "abdomen", "pelvis_bones", "head_ich"})
VALID_VERIFIER_STATUSES = frozenset({"VERIFIED_FINDING", "LIKELY_ARTIFACT", "INDETERMINATE", "UNVERIFIED_CANDIDATE", "SKIPPED"})
UNABLE_REASON_CODES = frozenset(
    {
        "OUT_OF_FOV",
        "UNSEGMENTED_ANATOMY",
        "CONTRAST_PHASE_INCOMPATIBLE",
        "MOTION_OR_STREAK_DEGRADED",
        "LOW_SLICE_RESOLUTION",
        "MODEL_WEIGHTS_UNAVAILABLE",
        "OOD_REJECTED",
    }
)
VALID_CALIBRATION_STATUSES = frozenset({"CALIBRATED", "UNCALIBRATED", "DETERMINISTIC_RULE"})
VALID_LONGITUDINAL_STATUSES = frozenset({"NEW", "RESOLVED", "STABLE", "ENLARGING", "REGRESSING", "UNABLE_TO_COMPARE"})
VALID_LATERALITIES = frozenset({"left", "right", "bilateral", "midline", "unspecified"})
VALID_POLARITIES = frozenset({"present", "absent", "uncertain"})
VALID_FEEDBACK_DECISIONS = frozenset({"ACCEPT", "EDIT", "REJECT"})


def _to_tuple_3_int(val: Any) -> Tuple[int, int, int]:
    if len(val) != 3:
        raise ValueError(f"Expected 3-tuple of ints, got {val!r}")
    return (int(val[0]), int(val[1]), int(val[2]))


def _to_tuple_3_float(val: Any) -> Tuple[float, float, float]:
    if len(val) != 3:
        raise ValueError(f"Expected 3-tuple of floats, got {val!r}")
    return (float(val[0]), float(val[1]), float(val[2]))


def _to_opt_tuple_3_float(val: Any) -> Optional[Tuple[float, float, float]]:
    if val is None:
        return None
    return _to_tuple_3_float(val)


def _to_opt_bbox6(val: Any) -> Optional[Tuple[int, int, int, int, int, int]]:
    if val is None:
        return None
    if len(val) != 6:
        raise ValueError(f"Expected 6-tuple bbox `(x0, x1, y0, y1, z0, z1)`, got {val!r}")
    return (int(val[0]), int(val[1]), int(val[2]), int(val[3]), int(val[4]), int(val[5]))


def _to_affine_tuple(mat: Sequence[Sequence[float]]) -> Tuple[Tuple[float, float, float, float], ...]:
    if len(mat) != 4 or any(len(row) != 4 for row in mat):
        raise ValueError("Expected a 4x4 spatial affine matrix.")
    return tuple((float(r[0]), float(r[1]), float(r[2]), float(r[3])) for r in mat)


@dataclass(frozen=True)
class NativeVolumeRef:
    """Disk-backed memory-mapped native-resolution CT volume descriptor (0.625–1.25 mm)."""

    series_uid: str
    memmap_path: str
    nifti_path: Optional[str]
    shape_xyz: Tuple[int, int, int]
    spacing_mm: Tuple[float, float, float]
    affine_4x4: Tuple[Tuple[float, float, float, float], ...]
    dtype: str = "float32"
    contrast_phase: str = "indeterminate"
    orientation_axcodes: str = "RAS"
    size_bytes: int = 0
    storage_backend: str = "binary_f32_mmap"

    def __post_init__(self) -> None:
        object.__setattr__(self, "shape_xyz", _to_tuple_3_int(self.shape_xyz))
        object.__setattr__(self, "spacing_mm", _to_tuple_3_float(self.spacing_mm))
        object.__setattr__(self, "affine_4x4", _to_affine_tuple(self.affine_4x4))
        if any(d <= 0 for d in self.shape_xyz):
            raise ValueError(f"NativeVolumeRef shape_xyz must be positive, got {self.shape_xyz}")
        if any(s <= 0.0 for s in self.spacing_mm):
            raise ValueError(f"NativeVolumeRef spacing_mm must be positive, got {self.spacing_mm}")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "NativeVolumeRef":
        return cls(
            series_uid=str(payload["series_uid"]),
            memmap_path=str(payload["memmap_path"]),
            nifti_path=str(payload["nifti_path"]) if payload.get("nifti_path") is not None else None,
            shape_xyz=_to_tuple_3_int(payload["shape_xyz"]),
            spacing_mm=_to_tuple_3_float(payload["spacing_mm"]),
            affine_4x4=_to_affine_tuple(payload["affine_4x4"]),
            dtype=str(payload.get("dtype", "float32")),
            contrast_phase=str(payload.get("contrast_phase", "indeterminate")),
            orientation_axcodes=str(payload.get("orientation_axcodes", "RAS")),
            size_bytes=int(payload.get("size_bytes", 0)),
            storage_backend=str(payload.get("storage_backend", "binary_f32_mmap")),
        )


@dataclass(frozen=True)
class CalibratedConfidence:
    """
    Versioned calibrated per-finding confidence replacing pseudo-probabilistic model-agreement tiers.
    Defaults to explicit `UNCALIBRATED` passthrough with `calibration_sample_n=0` until fitted
    on a local labeled validation cohort.
    """

    raw_score: Optional[float]
    calibrated_probability: Optional[float] = None
    calibration_method: str = "uncalibrated_passthrough"
    calibration_artifact_id: str = "uncalibrated_v4_init"
    calibration_sample_n: int = 0
    uncertainty_band: Optional[Tuple[float, float]] = None
    status: Literal["CALIBRATED", "UNCALIBRATED", "DETERMINISTIC_RULE"] = "UNCALIBRATED"

    def __post_init__(self) -> None:
        if self.status not in VALID_CALIBRATION_STATUSES:
            raise ValueError(f"Invalid calibration status '{self.status}'.")
        if self.calibration_sample_n < 0:
            raise ValueError("calibration_sample_n cannot be negative.")
        if self.status == "CALIBRATED" and self.calibration_sample_n <= 0:
            raise ValueError("CALIBRATED confidence requires calibration_sample_n > 0.")
        if self.calibrated_probability is not None:
            if not (0.0 <= float(self.calibrated_probability) <= 1.0):
                raise ValueError(f"calibrated_probability must be in [0, 1], got {self.calibrated_probability}")
        if self.uncertainty_band is not None:
            if len(self.uncertainty_band) != 2:
                raise ValueError("uncertainty_band must be a 2-tuple `(low, high)`.")
            object.__setattr__(
                self,
                "uncertainty_band",
                (float(self.uncertainty_band[0]), float(self.uncertainty_band[1])),
            )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "CalibratedConfidence":
        band = payload.get("uncertainty_band")
        return cls(
            raw_score=float(payload["raw_score"]) if payload.get("raw_score") is not None else None,
            calibrated_probability=(
                float(payload["calibrated_probability"])
                if payload.get("calibrated_probability") is not None
                else None
            ),
            calibration_method=str(payload.get("calibration_method", "uncalibrated_passthrough")),
            calibration_artifact_id=str(payload.get("calibration_artifact_id", "uncalibrated_v4_init")),
            calibration_sample_n=int(payload.get("calibration_sample_n", 0)),
            uncertainty_band=(float(band[0]), float(band[1])) if band is not None else None,
            status=payload.get("status", "UNCALIBRATED"),
        )


@dataclass(frozen=True)
class UnableToAssessFlag:
    """Explicit non-speculation record emitted whenever anatomy/pathology cannot be evaluated."""

    region: str
    reason_code: UnableReasonCode
    detail: str
    affected_findings: Tuple[str, ...] = ()
    mitigation_note: str = ""

    def __post_init__(self) -> None:
        if self.reason_code not in UNABLE_REASON_CODES:
            raise ValueError(
                f"Invalid reason_code '{self.reason_code}'. Valid codes: {sorted(UNABLE_REASON_CODES)}"
            )
        object.__setattr__(self, "affected_findings", tuple(str(x) for x in self.affected_findings))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "UnableToAssessFlag":
        return cls(
            region=str(payload["region"]),
            reason_code=payload["reason_code"],
            detail=str(payload["detail"]),
            affected_findings=tuple(payload.get("affected_findings") or ()),
            mitigation_note=str(payload.get("mitigation_note", "")),
        )


@dataclass(frozen=True)
class CandidateFinding:
    """Structured 3D detector or deterministic HU proposal passed to refinement and VLM verification."""

    finding_id: str
    region: AnatomicalRegion
    series_uid: str
    source_detector: str
    finding_type: str
    anatomical_location: str
    bbox_xyz_coarse: Optional[Tuple[int, int, int, int, int, int]] = None
    bbox_xyz_native: Optional[Tuple[int, int, int, int, int, int]] = None
    centroid_xyz_native: Optional[Tuple[float, float, float]] = None
    peak_z_native: Optional[int] = None
    peak_z_coarse: Optional[int] = None
    max_3d_diameter_mm: Optional[float] = None
    axis_dimensions_mm: Optional[Tuple[float, float, float]] = None
    volume_cc: Optional[float] = None
    mean_hu: Optional[float] = None
    std_hu: Optional[float] = None
    hu_delta_vs_parenchyma: Optional[float] = None
    mask_id: Optional[str] = None
    mask_path: Optional[str] = None
    raw_score: Optional[float] = None
    calibrated_confidence: Optional[CalibratedConfidence] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.region not in VALID_ANATOMICAL_REGIONS:
            raise ValueError(
                f"Invalid CandidateFinding region '{self.region}'. Valid: {sorted(VALID_ANATOMICAL_REGIONS)}"
            )
        object.__setattr__(self, "bbox_xyz_coarse", _to_opt_bbox6(self.bbox_xyz_coarse))
        object.__setattr__(self, "bbox_xyz_native", _to_opt_bbox6(self.bbox_xyz_native))
        object.__setattr__(self, "centroid_xyz_native", _to_opt_tuple_3_float(self.centroid_xyz_native))
        object.__setattr__(self, "axis_dimensions_mm", _to_opt_tuple_3_float(self.axis_dimensions_mm))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "CandidateFinding":
        cal_raw = payload.get("calibrated_confidence")
        return cls(
            finding_id=str(payload["finding_id"]),
            region=payload["region"],
            series_uid=str(payload["series_uid"]),
            source_detector=str(payload["source_detector"]),
            finding_type=str(payload["finding_type"]),
            anatomical_location=str(payload["anatomical_location"]),
            bbox_xyz_coarse=_to_opt_bbox6(payload.get("bbox_xyz_coarse")),
            bbox_xyz_native=_to_opt_bbox6(payload.get("bbox_xyz_native")),
            centroid_xyz_native=_to_opt_tuple_3_float(payload.get("centroid_xyz_native")),
            peak_z_native=int(payload["peak_z_native"]) if payload.get("peak_z_native") is not None else None,
            peak_z_coarse=int(payload["peak_z_coarse"]) if payload.get("peak_z_coarse") is not None else None,
            max_3d_diameter_mm=(
                float(payload["max_3d_diameter_mm"]) if payload.get("max_3d_diameter_mm") is not None else None
            ),
            axis_dimensions_mm=_to_opt_tuple_3_float(payload.get("axis_dimensions_mm")),
            volume_cc=float(payload["volume_cc"]) if payload.get("volume_cc") is not None else None,
            mean_hu=float(payload["mean_hu"]) if payload.get("mean_hu") is not None else None,
            std_hu=float(payload["std_hu"]) if payload.get("std_hu") is not None else None,
            hu_delta_vs_parenchyma=(
                float(payload["hu_delta_vs_parenchyma"])
                if payload.get("hu_delta_vs_parenchyma") is not None
                else None
            ),
            mask_id=str(payload["mask_id"]) if payload.get("mask_id") is not None else None,
            mask_path=str(payload["mask_path"]) if payload.get("mask_path") is not None else None,
            raw_score=float(payload["raw_score"]) if payload.get("raw_score") is not None else None,
            calibrated_confidence=CalibratedConfidence.from_dict(cal_raw) if isinstance(cal_raw, dict) else None,
            metadata=dict(payload.get("metadata") or {}),
        )


@dataclass(frozen=True)
class CandidateVerificationResult:
    """Output of MedGemma 2 inspecting a candidate-centered multi-window RGB slab stack."""

    finding_id: str
    verifier_model_id: str
    verifier_status: VerifierStatus
    artifact_subtype: Optional[str]
    clinical_description: str
    slice_indices_inspected: Tuple[int, ...]
    tokens_per_slice: int
    verifier_raw_score: Optional[float] = None
    thinking_trace: Optional[str] = None
    latency_sec: float = 0.0
    raw_output_preview: Optional[str] = None

    def __post_init__(self) -> None:
        if self.verifier_status not in VALID_VERIFIER_STATUSES:
            raise ValueError(f"Invalid verifier_status '{self.verifier_status}'.")
        object.__setattr__(self, "slice_indices_inspected", tuple(int(z) for z in self.slice_indices_inspected))

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "CandidateVerificationResult":
        return cls(
            finding_id=str(payload["finding_id"]),
            verifier_model_id=str(payload["verifier_model_id"]),
            verifier_status=payload["verifier_status"],
            artifact_subtype=str(payload["artifact_subtype"]) if payload.get("artifact_subtype") is not None else None,
            clinical_description=str(payload["clinical_description"]),
            slice_indices_inspected=tuple(int(z) for z in (payload.get("slice_indices_inspected") or ())),
            tokens_per_slice=int(payload.get("tokens_per_slice", 70)),
            verifier_raw_score=(
                float(payload["verifier_raw_score"]) if payload.get("verifier_raw_score") is not None else None
            ),
            thinking_trace=str(payload["thinking_trace"]) if payload.get("thinking_trace") is not None else None,
            latency_sec=float(payload.get("latency_sec", 0.0)),
            raw_output_preview=(
                str(payload["raw_output_preview"]) if payload.get("raw_output_preview") is not None else None
            ),
        )


@dataclass(frozen=True)
class EvidenceLink:
    """Mandatory provenance anchor bound to every positive finding sentence in a draft report."""

    finding_id: str
    region: str
    series_uid: str
    z_slice: Optional[int]
    mask_id: Optional[str]
    measurement_value: Optional[float]
    measurement_unit: Optional[str]
    mean_hu: Optional[float]
    source_detector: str
    verifier_status: VerifierStatus
    calibrated_confidence: Optional[float] = None

    def __post_init__(self) -> None:
        if self.verifier_status not in VALID_VERIFIER_STATUSES:
            raise ValueError(f"Invalid EvidenceLink verifier_status '{self.verifier_status}'.")

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "EvidenceLink":
        return cls(
            finding_id=str(payload["finding_id"]),
            region=str(payload["region"]),
            series_uid=str(payload["series_uid"]),
            z_slice=int(payload["z_slice"]) if payload.get("z_slice") is not None else None,
            mask_id=str(payload["mask_id"]) if payload.get("mask_id") is not None else None,
            measurement_value=(
                float(payload["measurement_value"]) if payload.get("measurement_value") is not None else None
            ),
            measurement_unit=(
                str(payload["measurement_unit"]) if payload.get("measurement_unit") is not None else None
            ),
            mean_hu=float(payload["mean_hu"]) if payload.get("mean_hu") is not None else None,
            source_detector=str(payload["source_detector"]),
            verifier_status=payload["verifier_status"],
            calibrated_confidence=(
                float(payload["calibrated_confidence"])
                if payload.get("calibrated_confidence") is not None
                else None
            ),
        )


@dataclass(frozen=True)
class EvidenceLinkedSentence:
    """Single report sentence linked to >= 1 validated `EvidenceLink` or quarantined."""

    sentence_id: str
    section: str
    text: str
    evidence_links: Tuple[EvidenceLink, ...]
    quarantined: bool = False
    quarantine_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "EvidenceLinkedSentence":
        links = tuple(EvidenceLink.from_dict(x) for x in (payload.get("evidence_links") or ()))
        return cls(
            sentence_id=str(payload["sentence_id"]),
            section=str(payload["section"]),
            text=str(payload["text"]),
            evidence_links=links,
            quarantined=bool(payload.get("quarantined", False)),
            quarantine_reason=(
                str(payload["quarantine_reason"]) if payload.get("quarantine_reason") is not None else None
            ),
        )


@dataclass(frozen=True)
class EvidenceGateResult:
    """Deterministic post-generation gate enforcing zero ungrounded positive claims."""

    passed: bool
    verified_sentences: Tuple[EvidenceLinkedSentence, ...]
    unverified_vlm_notes: Tuple[EvidenceLinkedSentence, ...]
    dropped_count: int
    quarantined_count: int
    violation_reasons: Tuple[str, ...]

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "EvidenceGateResult":
        return cls(
            passed=bool(payload["passed"]),
            verified_sentences=tuple(
                EvidenceLinkedSentence.from_dict(x) for x in (payload.get("verified_sentences") or ())
            ),
            unverified_vlm_notes=tuple(
                EvidenceLinkedSentence.from_dict(x) for x in (payload.get("unverified_vlm_notes") or ())
            ),
            dropped_count=int(payload.get("dropped_count", 0)),
            quarantined_count=int(payload.get("quarantined_count", 0)),
            violation_reasons=tuple(str(x) for x in (payload.get("violation_reasons") or ())),
        )


# -----------------------------------------------------------------------------
# Pure-Python 4x4 Spatial Affine Coordinate Bijection (Coarse <-> Native Space)
# -----------------------------------------------------------------------------

def invert_affine_4x4(
    affine_4x4: Sequence[Sequence[float]],
) -> Tuple[Tuple[float, float, float, float], ...]:
    """Invert a non-singular 4x4 affine transformation matrix using Gauss-Jordan elimination."""
    aff = _to_affine_tuple(affine_4x4)
    aug: List[List[float]] = [
        list(aff[r]) + [1.0 if r == c else 0.0 for c in range(4)]
        for r in range(4)
    ]
    for col in range(4):
        pivot_row = max(range(col, 4), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot_row][col]) < 1e-12:
            raise ValueError("Affine matrix is singular and cannot be inverted.")
        if pivot_row != col:
            aug[col], aug[pivot_row] = aug[pivot_row], aug[col]
        piv = aug[col][col]
        aug[col] = [v / piv for v in aug[col]]
        for r in range(4):
            if r != col and aug[r][col] != 0.0:
                factor = aug[r][col]
                aug[r] = [aug[r][c] - factor * aug[col][c] for c in range(8)]
    return tuple((aug[r][4], aug[r][5], aug[r][6], aug[r][7]) for r in range(4))


def voxel_to_world_mm(
    voxel_xyz: Sequence[float],
    affine_4x4: Sequence[Sequence[float]],
) -> Tuple[float, float, float]:
    """Transform continuous voxel coordinates `(i, j, k)` into physical world mm `(x, y, z)`."""
    aff = _to_affine_tuple(affine_4x4)
    vx, vy, vz = float(voxel_xyz[0]), float(voxel_xyz[1]), float(voxel_xyz[2])
    return (
        aff[0][0] * vx + aff[0][1] * vy + aff[0][2] * vz + aff[0][3],
        aff[1][0] * vx + aff[1][1] * vy + aff[1][2] * vz + aff[1][3],
        aff[2][0] * vx + aff[2][1] * vy + aff[2][2] * vz + aff[2][3],
    )


def world_mm_to_voxel(
    world_xyz: Sequence[float],
    inv_affine_4x4: Sequence[Sequence[float]],
) -> Tuple[float, float, float]:
    """Transform physical world mm `(x, y, z)` into continuous voxel coordinates using pre-inverted affine."""
    return voxel_to_world_mm(world_xyz, inv_affine_4x4)


def coarse_to_native_voxel(
    voxel_coarse: Sequence[float],
    coarse_affine: Sequence[Sequence[float]],
    native_affine: Sequence[Sequence[float]],
) -> Tuple[float, float, float]:
    """Map a continuous voxel coordinate from the coarse atlas grid to the native-resolution grid."""
    world = voxel_to_world_mm(voxel_coarse, coarse_affine)
    return world_mm_to_voxel(world, invert_affine_4x4(native_affine))


def native_to_coarse_voxel(
    voxel_native: Sequence[float],
    native_affine: Sequence[Sequence[float]],
    coarse_affine: Sequence[Sequence[float]],
) -> Tuple[float, float, float]:
    """Map a continuous voxel coordinate from the native-resolution grid to the coarse atlas grid."""
    world = voxel_to_world_mm(voxel_native, native_affine)
    return world_mm_to_voxel(world, invert_affine_4x4(coarse_affine))


def _map_bbox_between_grids(
    bbox_src: Sequence[int],
    src_affine: Sequence[Sequence[float]],
    dst_affine: Sequence[Sequence[float]],
    dst_shape_xyz: Sequence[int],
    pad_mm: float = 0.0,
    dst_spacing_mm: Optional[Sequence[float]] = None,
) -> Tuple[int, int, int, int, int, int]:
    """Map an inclusive `(x0, x1, y0, y1, z0, z1)` voxel bbox accurately across two 4x4 affine grids."""
    if len(bbox_src) != 6:
        raise ValueError(f"Expected 6-tuple bbox, got {bbox_src!r}")
    nx, ny, nz = _to_tuple_3_int(dst_shape_xyz)
    inv_dst = invert_affine_4x4(dst_affine)
    xs_src = (float(bbox_src[0]), float(bbox_src[1]))
    ys_src = (float(bbox_src[2]), float(bbox_src[3]))
    zs_src = (float(bbox_src[4]), float(bbox_src[5]))

    mapped_x: List[float] = []
    mapped_y: List[float] = []
    mapped_z: List[float] = []
    for sx in xs_src:
        for sy in ys_src:
            for sz in zs_src:
                wx, wy, wz = voxel_to_world_mm((sx, sy, sz), src_affine)
                dx, dy, dz = world_mm_to_voxel((wx, wy, wz), inv_dst)
                mapped_x.append(dx)
                mapped_y.append(dy)
                mapped_z.append(dz)

    if pad_mm > 0.0:
        if dst_spacing_mm is None:
            dst_aff = _to_affine_tuple(dst_affine)
            dst_sp = tuple(
                max(math.sqrt(dst_aff[0][c] ** 2 + dst_aff[1][c] ** 2 + dst_aff[2][c] ** 2), 1e-6)
                for c in range(3)
            )
        else:
            dst_sp = tuple(max(float(s), 1e-6) for s in dst_spacing_mm[:3])
        px = float(pad_mm) / dst_sp[0]
        py = float(pad_mm) / dst_sp[1]
        pz = float(pad_mm) / dst_sp[2]
    else:
        px = py = pz = 0.0

    x0 = max(0, min(nx - 1, int(math.floor(min(mapped_x) - px))))
    x1 = max(x0, min(nx - 1, int(math.ceil(max(mapped_x) + px))))
    y0 = max(0, min(ny - 1, int(math.floor(min(mapped_y) - py))))
    y1 = max(y0, min(ny - 1, int(math.ceil(max(mapped_y) + py))))
    z0 = max(0, min(nz - 1, int(math.floor(min(mapped_z) - pz))))
    z1 = max(z0, min(nz - 1, int(math.ceil(max(mapped_z) + pz))))
    return (x0, x1, y0, y1, z0, z1)


def coarse_to_native_bbox(
    bbox_coarse: Sequence[int],
    coarse_affine: Sequence[Sequence[float]],
    native_affine: Sequence[Sequence[float]],
    native_shape_xyz: Sequence[int],
    pad_mm: float = 0.0,
    native_spacing_mm: Optional[Sequence[float]] = None,
) -> Tuple[int, int, int, int, int, int]:
    """Project an inclusive coarse-atlas bbox into native-resolution voxel space with optional mm padding."""
    return _map_bbox_between_grids(
        bbox_coarse, coarse_affine, native_affine, native_shape_xyz, pad_mm=pad_mm, dst_spacing_mm=native_spacing_mm
    )


def native_to_coarse_bbox(
    bbox_native: Sequence[int],
    native_affine: Sequence[Sequence[float]],
    coarse_affine: Sequence[Sequence[float]],
    coarse_shape_xyz: Sequence[int],
    pad_mm: float = 0.0,
    coarse_spacing_mm: Optional[Sequence[float]] = None,
) -> Tuple[int, int, int, int, int, int]:
    """Project an inclusive native-resolution bbox back into coarse-atlas voxel space."""
    return _map_bbox_between_grids(
        bbox_native, native_affine, coarse_affine, coarse_shape_xyz, pad_mm=pad_mm, dst_spacing_mm=coarse_spacing_mm
    )


# -----------------------------------------------------------------------------
# OmniRad SI v4.1 Sprint 5: Attribute-Aware Finding & Longitudinal Contracts
# -----------------------------------------------------------------------------

@dataclass(frozen=True)
class FindingAttributeRecord:
    """Structured QureRadEmbed-style finding representation across 3D masks and prior text reports."""

    finding_id: str
    organ: str
    subregion_lobe: str = "unspecified"
    laterality: str = "unspecified"
    finding_category: str = "unspecified"
    morphology_attenuation: str = "unspecified"
    max_diameter_mm: Optional[float] = None
    volume_cc: Optional[float] = None
    certainty_status: str = "INDETERMINATE"
    polarity: str = "present"
    study_date: Optional[str] = None
    source: str = "current_3d"

    def __post_init__(self) -> None:
        lat = str(self.laterality or "unspecified").strip().lower()
        if lat not in VALID_LATERALITIES:
            lat = "unspecified"
        object.__setattr__(self, "laterality", lat)
        pol = str(self.polarity or "present").strip().lower()
        if pol not in VALID_POLARITIES:
            pol = "present"
        object.__setattr__(self, "polarity", pol)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "FindingAttributeRecord":
        return cls(
            finding_id=str(payload["finding_id"]),
            organ=str(payload.get("organ") or "unspecified"),
            subregion_lobe=str(payload.get("subregion_lobe") or "unspecified"),
            laterality=str(payload.get("laterality") or "unspecified"),
            finding_category=str(payload.get("finding_category") or "unspecified"),
            morphology_attenuation=str(payload.get("morphology_attenuation") or "unspecified"),
            max_diameter_mm=(
                float(payload["max_diameter_mm"]) if payload.get("max_diameter_mm") is not None else None
            ),
            volume_cc=float(payload["volume_cc"]) if payload.get("volume_cc") is not None else None,
            certainty_status=str(payload.get("certainty_status") or "INDETERMINATE"),
            polarity=str(payload.get("polarity") or "present"),
            study_date=str(payload["study_date"]) if payload.get("study_date") is not None else None,
            source=str(payload.get("source") or "current_3d"),
        )


@dataclass(frozen=True)
class LongitudinalDeltaRecord:
    """Deterministic RECIST 1.1 & volumetric delta between matched current and prior findings."""

    current_finding_id: Optional[str]
    prior_finding_id: Optional[str]
    organ: str
    laterality: str
    finding_category: str
    status: LongitudinalStatus
    current_diameter_mm: Optional[float] = None
    prior_diameter_mm: Optional[float] = None
    diameter_delta_mm: Optional[float] = None
    diameter_delta_pct: Optional[float] = None
    current_volume_cc: Optional[float] = None
    prior_volume_cc: Optional[float] = None
    volume_delta_cc: Optional[float] = None
    volume_delta_pct: Optional[float] = None
    interval_days: Optional[int] = None
    volume_doubling_time_days: Optional[float] = None
    warped_iou: Optional[float] = None
    attribute_similarity: Optional[float] = None
    fused_match_score: Optional[float] = None
    registration_method: str = "unavailable"
    deformable_registration_used: bool = False
    disclosure_note: str = ""
    growth_criteria: str = "recist_1_1"

    def __post_init__(self) -> None:
        if self.status not in VALID_LONGITUDINAL_STATUSES:
            raise ValueError(
                f"Invalid LongitudinalDeltaRecord status '{self.status}'. "
                f"Valid: {sorted(VALID_LONGITUDINAL_STATUSES)}"
            )

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Dict[str, Any]) -> "LongitudinalDeltaRecord":
        def _opt_f(k: str) -> Optional[float]:
            return float(payload[k]) if payload.get(k) is not None else None

        return cls(
            current_finding_id=str(payload["current_finding_id"]) if payload.get("current_finding_id") is not None else None,
            prior_finding_id=str(payload["prior_finding_id"]) if payload.get("prior_finding_id") is not None else None,
            organ=str(payload.get("organ") or "unspecified"),
            laterality=str(payload.get("laterality") or "unspecified"),
            finding_category=str(payload.get("finding_category") or "unspecified"),
            status=payload["status"],
            current_diameter_mm=_opt_f("current_diameter_mm"),
            prior_diameter_mm=_opt_f("prior_diameter_mm"),
            diameter_delta_mm=_opt_f("diameter_delta_mm"),
            diameter_delta_pct=_opt_f("diameter_delta_pct"),
            current_volume_cc=_opt_f("current_volume_cc"),
            prior_volume_cc=_opt_f("prior_volume_cc"),
            volume_delta_cc=_opt_f("volume_delta_cc"),
            volume_delta_pct=_opt_f("volume_delta_pct"),
            interval_days=int(payload["interval_days"]) if payload.get("interval_days") is not None else None,
            volume_doubling_time_days=_opt_f("volume_doubling_time_days"),
            warped_iou=_opt_f("warped_iou"),
            attribute_similarity=_opt_f("attribute_similarity"),
            fused_match_score=_opt_f("fused_match_score"),
            registration_method=str(payload.get("registration_method") or "unavailable"),
            deformable_registration_used=bool(payload.get("deformable_registration_used", False)),
            disclosure_note=str(payload.get("disclosure_note") or ""),
            growth_criteria=str(payload.get("growth_criteria") or "recist_1_1"),
        )
