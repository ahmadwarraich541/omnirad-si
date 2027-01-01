"""
Quarantined Non-Commercial / Research Benchmark Adapters (`research_benchmarks/`, v3.1).

`PRODUCTION_DISABLED = True`

This package holds legacy / research-only models (`BiomedParseV2Segmenter`, `CTChat3DModel`,
`Med3DVLMModel`, `M3DLaMedModel`) so they are strictly isolated from ALL clinical
production execution paths (`pipeline/`, `config/`, `ui/`, `monailabel_app/`).
"""

PRODUCTION_DISABLED = True

from .biomedparse_legacy import BiomedParseV2Segmenter
from .ct_chat_3d import CTChat3DModel, should_run_ct_chat
from .general_3d_eval import (
    M3DLaMedModel,
    Med3DVLMModel,
    preprocess_m3d_lamed_volume,
    preprocess_med3dvlm_volume,
)

__all__ = [
    "PRODUCTION_DISABLED",
    "BiomedParseV2Segmenter",
    "CTChat3DModel",
    "M3DLaMedModel",
    "Med3DVLMModel",
    "preprocess_m3d_lamed_volume",
    "preprocess_med3dvlm_volume",
    "should_run_ct_chat",
]
