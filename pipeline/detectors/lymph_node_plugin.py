"""
Pluggable Axillary / Mediastinal / Pelvic Lymph Node 3D Detector (`pipeline/detectors/lymph_node_plugin.py`).

Clean `Base3DDetector` extension point for a dedicated native-resolution lymph node 3D detector.
Until a trained checkpoint runner is provided, gracefully emits `UnableToAssessFlag` rather than
silently asserting lymph nodes are negative.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from pipeline.detectors.base import Base3DDetector, DetectorRunOutput, make_finding_id
from pipeline.schemas import (
    AnatomicalRegion,
    CalibratedConfidence,
    CandidateFinding,
    NativeVolumeRef,
    UnableToAssessFlag,
)


class LymphNode3DDetectorPlugin(Base3DDetector):
    """Pluggable `Base3DDetector` slot for axillary, mediastinal, and pelvic lymph node detection."""

    name = "lymph_node_3d_plugin"
    target_region: AnatomicalRegion = "thorax_breast_axilla"
    requires_native_res = True

    def __init__(
        self,
        checkpoint_path: Optional[str | Path] = None,
        infer_fn: Optional[Callable[[NativeVolumeRef, Optional[Dict[str, Any]]], List[Dict[str, Any]]]] = None,
        region_override: Optional[AnatomicalRegion] = None,
    ) -> None:
        self.checkpoint_path = Path(checkpoint_path).expanduser().resolve() if checkpoint_path else None
        self._infer_fn = infer_fn
        if region_override is not None:
            self.target_region = region_override

    def is_available(self) -> bool:
        if self._infer_fn is not None:
            return True
        return self.checkpoint_path is not None and self.checkpoint_path.is_file()

    def detect(
        self,
        native_ref: Optional[NativeVolumeRef],
        organ_label_map_coarse: Optional[Any],
        coarse_affine: Optional[Sequence[Sequence[float]]] = None,
        coarse_shape_xyz: Optional[Tuple[int, int, int]] = None,
        context: Optional[Dict[str, Any]] = None,
        memory_release_cb: Optional[Callable[[str], Any]] = None,
    ) -> DetectorRunOutput:
        try:
            if not self.is_available():
                flag = UnableToAssessFlag(
                    region=self.target_region,
                    reason_code="UNSEGMENTED_ANATOMY",
                    detail=(
                        "Dedicated 3D axillary/mediastinal lymph node detector weights are not installed; "
                        "lymph node stations cannot be automatically cleared."
                    ),
                    affected_findings=("axillary lymphadenopathy", "mediastinal lymphadenopathy"),
                    mitigation_note="Plug in a validated lymph node 3D detector checkpoint or perform manual PACS review.",
                )
                return DetectorRunOutput(
                    detector_name=self.name,
                    status="UNABLE_TO_ASSESS",
                    unable_flags=(flag,),
                )

            if native_ref is None:
                flag = UnableToAssessFlag(
                    region=self.target_region,
                    reason_code="LOW_SLICE_RESOLUTION",
                    detail="Native-resolution memmap volume unavailable for lymph node plugin.",
                    affected_findings=("lymphadenopathy",),
                )
                return DetectorRunOutput(
                    detector_name=self.name,
                    status="UNABLE_TO_ASSESS",
                    unable_flags=(flag,),
                )

            if self._infer_fn is None:
                flag = UnableToAssessFlag(
                    region=self.target_region,
                    reason_code="MODEL_WEIGHTS_UNAVAILABLE",
                    detail=f"Checkpoint '{self.checkpoint_path}' present but no runner `infer_fn` registered.",
                    affected_findings=("lymphadenopathy",),
                )
                return DetectorRunOutput(
                    detector_name=self.name,
                    status="UNABLE_TO_ASSESS",
                    unable_flags=(flag,),
                )

            raw_dets = list(self._infer_fn(native_ref, context) or [])
            candidates: List[CandidateFinding] = []
            for idx, det in enumerate(raw_dets, start=1):
                if not isinstance(det, dict):
                    continue
                loc = str(det.get("anatomical_location") or "axillary station")
                region: AnatomicalRegion = det.get("region") or self.target_region
                score = float(det["score"]) if det.get("score") is not None else None
                peak_z_nat = int(det["peak_z_native"]) if det.get("peak_z_native") is not None else None
                candidates.append(
                    CandidateFinding(
                        finding_id=make_finding_id(region, "lymph node", peak_z_nat, idx),
                        region=region,
                        series_uid=native_ref.series_uid,
                        source_detector=self.name,
                        finding_type=str(det.get("finding_type") or "lymph node enlargement"),
                        anatomical_location=loc,
                        bbox_xyz_native=tuple(int(v) for v in det["bbox_xyz_native"]) if det.get("bbox_xyz_native") else None,
                        bbox_xyz_coarse=tuple(int(v) for v in det["bbox_xyz_coarse"]) if det.get("bbox_xyz_coarse") else None,
                        centroid_xyz_native=tuple(float(v) for v in det["centroid_xyz_native"]) if det.get("centroid_xyz_native") else None,
                        peak_z_native=peak_z_nat,
                        max_3d_diameter_mm=float(det["short_axis_mm"]) if det.get("short_axis_mm") is not None else None,
                        mean_hu=float(det["mean_hu"]) if det.get("mean_hu") is not None else None,
                        raw_score=score,
                        calibrated_confidence=CalibratedConfidence(raw_score=score),
                        metadata=dict(det.get("metadata") or {}),
                    )
                )

            return DetectorRunOutput(
                detector_name=self.name,
                status="COMPLETED",
                candidates=tuple(candidates),
            )
        finally:
            self.unload()
            if memory_release_cb is not None:
                memory_release_cb(f"after_{self.name}")
