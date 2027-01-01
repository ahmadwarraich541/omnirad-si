"""
OmniRad SI v4.0 Native-Resolution 3D Detectors & Unified Candidate Queue (`pipeline/detectors`).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from pipeline.detectors.base import (
    Base3DDetector,
    DetectorRunOutput,
    classify_anatomical_region,
    make_finding_id,
)
from pipeline.detectors.coarse_global_ml_decoder import (
    COARSE_ML_DECODER_CLASSES,
    CoarseGlobalMultiLabelDetector,
)
from pipeline.detectors.hu_candidate_adapter import DeterministicHUCandidateDetector
from pipeline.detectors.lymph_node_plugin import LymphNode3DDetectorPlugin
from pipeline.detectors.monai_lung_nodule import MonaiLungNodule3DDetector
from pipeline.schemas import CandidateFinding, NativeVolumeRef, UnableToAssessFlag


def run_unified_detector_queue(
    detectors: Sequence[Base3DDetector],
    native_ref: Optional[NativeVolumeRef],
    organ_label_map_coarse: Optional[Any],
    coarse_affine: Optional[Sequence[Sequence[float]]] = None,
    coarse_shape_xyz: Optional[Tuple[int, int, int]] = None,
    context: Optional[Dict[str, Any]] = None,
    memory_release_cb: Optional[Callable[[str], Any]] = None,
    output_json_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """
    Execute a sequence of `Base3DDetector` instances strictly one-at-a-time with memory-release
    barriers between detectors, aggregating standardized `CandidateFinding` and
    `UnableToAssessFlag` queues for Sprint 3's regional VLM verifier.
    """
    all_candidates: List[CandidateFinding] = []
    all_unable: List[UnableToAssessFlag] = []
    detector_summaries: List[Dict[str, Any]] = []
    by_region: Dict[str, List[str]] = {
        "thorax_breast_axilla": [],
        "abdomen": [],
        "pelvis_bones": [],
        "head_ich": [],
    }

    for det in detectors:
        out = det.detect(
            native_ref=native_ref,
            organ_label_map_coarse=organ_label_map_coarse,
            coarse_affine=coarse_affine,
            coarse_shape_xyz=coarse_shape_xyz,
            context=context,
            memory_release_cb=memory_release_cb,
        )
        all_candidates.extend(out.candidates)
        all_unable.extend(out.unable_flags)
        for c in out.candidates:
            by_region.setdefault(c.region, []).append(c.finding_id)
        detector_summaries.append(
            {
                "detector_name": out.detector_name,
                "status": out.status,
                "candidate_count": len(out.candidates),
                "unable_flag_count": len(out.unable_flags),
                "metadata": dict(out.metadata),
            }
        )

    # Deduplicate identical unable flags (region, reason_code, detail)
    dedup_unable: List[UnableToAssessFlag] = []
    seen_u = set()
    for uf in all_unable:
        key = (uf.region, uf.reason_code, uf.detail)
        if key not in seen_u:
            seen_u.add(key)
            dedup_unable.append(uf)

    payload: Dict[str, Any] = {
        "schema_version": "4.0",
        "stage": "v4_candidates",
        "candidate_count": len(all_candidates),
        "candidates": [c.to_dict() for c in all_candidates],
        "candidates_by_region": by_region,
        "unable_to_assess": [u.to_dict() for u in dedup_unable],
        "detector_summaries": detector_summaries,
    }
    if output_json_path is not None:
        dest = Path(output_json_path).expanduser().resolve()
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


__all__ = [
    "Base3DDetector",
    "COARSE_ML_DECODER_CLASSES",
    "CoarseGlobalMultiLabelDetector",
    "DetectorRunOutput",
    "DeterministicHUCandidateDetector",
    "LymphNode3DDetectorPlugin",
    "MonaiLungNodule3DDetector",
    "classify_anatomical_region",
    "make_finding_id",
    "run_unified_detector_queue",
]
