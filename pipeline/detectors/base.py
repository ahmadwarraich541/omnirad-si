"""
Base Interface for Native-Resolution 3D Detectors (`pipeline/detectors/base.py`, v4.0 Sprint 2).

Defines `Base3DDetector`, `DetectorRunOutput`, deterministic anatomical-region routing
(`thorax_breast_axilla`, `abdomen`, `pelvis_bones`, `head_ich`), and safe memory-handoff
helpers so all detectors share one standardized `CandidateFinding` / `UnableToAssessFlag`
contract feeding Sprint 3's regional VLM verifier.
"""

from __future__ import annotations

import abc
import gc
import re
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Dict, Optional, Sequence, Tuple

from pipeline.schemas import (
    AnatomicalRegion,
    CandidateFinding,
    NativeVolumeRef,
    UnableToAssessFlag,
)


def make_finding_id(region: str, finding_type: str, peak_z: Optional[int], idx: int) -> str:
    """Create a deterministic, HTML/JSON-safe finding ID."""
    slug = re.sub(r"[^a-z0-9]+", "_", str(finding_type or "finding").lower()).strip("_")[:28] or "finding"
    reg_short = str(region or "abd").split("_")[0]
    z_part = f"z{int(peak_z)}" if peak_z is not None else "zna"
    return f"{reg_short}_{slug}_{z_part}_{int(idx)}"


def classify_anatomical_region(
    location_or_organ: str,
    finding_type: str = "",
) -> AnatomicalRegion:
    """Map an organ, subregion, or finding type deterministically to a v4.0 reading region."""
    txt = f"{location_or_organ} {finding_type}".lower()
    if any(k in txt for k in ("brain", "intracranial", "head", "hemorrhage", "ich", "hydrocephalus", "subdural")):
        return "head_ich"
    if any(
        k in txt
        for k in (
            "lung",
            "pulmonary",
            "pleura",
            "pneumothorax",
            "breast",
            "axill",
            "mediastin",
            "thorax",
            "chest wall",
            "consolidation",
            "heart",
            "pericard",
        )
    ):
        return "thorax_breast_axilla"
    if any(
        k in txt
        for k in (
            "pelvi",
            "bladder",
            "prostate",
            "uterus",
            "ovary",
            "sacrum",
            "spine",
            "vertebr",
            "bone",
            "osseous",
            "sclerotic",
            "lytic",
            "iliac",
            "hip",
            "femur",
        )
    ):
        return "pelvis_bones"
    return "abdomen"


def default_release_cuda_and_gc() -> None:
    """Release Python objects and CUDA allocator cache safely without hard torch dependency."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except Exception:
        pass


@dataclass(frozen=True)
class DetectorRunOutput:
    """Standardized output bundle emitted by every v4.0 3D detector."""

    detector_name: str
    status: str  # "COMPLETED", "UNABLE_TO_ASSESS", "SKIPPED_DISABLED", "FAILED"
    candidates: Tuple[CandidateFinding, ...] = ()
    unable_flags: Tuple[UnableToAssessFlag, ...] = ()
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "detector_name": self.detector_name,
            "status": self.status,
            "candidate_count": len(self.candidates),
            "candidates": [c.to_dict() for c in self.candidates],
            "unable_to_assess": [u.to_dict() for u in self.unable_flags],
            "metadata": dict(self.metadata),
        }


class Base3DDetector(abc.ABC):
    """Abstract base class for pluggable native-resolution 3D CT detectors."""

    name: str = "base_3d_detector"
    target_region: AnatomicalRegion = "abdomen"
    requires_native_res: bool = True

    @abc.abstractmethod
    def is_available(self) -> bool:
        """Return True if detector weights/runtime are ready for execution."""

    def load(self) -> None:
        """Optional lazy weight loading hook called right before `detect()`."""

    @abc.abstractmethod
    def detect(
        self,
        native_ref: Optional[NativeVolumeRef],
        organ_label_map_coarse: Optional[Any],
        coarse_affine: Optional[Sequence[Sequence[float]]] = None,
        coarse_shape_xyz: Optional[Tuple[int, int, int]] = None,
        context: Optional[Dict[str, Any]] = None,
        memory_release_cb: Optional[Callable[[str], Any]] = None,
    ) -> DetectorRunOutput:
        """Run detection and return standardized `CandidateFinding` / `UnableToAssessFlag` items."""

    def unload(self) -> None:
        """Release model weights and GPU VRAM immediately after inference."""
        default_release_cuda_and_gc()
