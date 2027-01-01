"""
Quarantined Research Benchmark: Legacy Text-Prompted Segmenter (`research_benchmarks/biomedparse_legacy.py`).
`PRODUCTION_DISABLED = True` — Replaced by nnU-Net v2 + TotalSegmentator + deterministic HU gates in v3.1.
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

PRODUCTION_DISABLED = True


class BiomedParseV2Segmenter:
    """Quarantined placeholder preventing accidental production instantiation."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        self.args = args
        self.kwargs = kwargs

    def load_model(self) -> None:
        raise RuntimeError(
            "BiomedParseV2Segmenter is quarantined under `research_benchmarks/` (`PRODUCTION_DISABLED=True`). "
            "Use `NNUNetV2TaskAdapter` or `TotalSegmentatorAdapter` in v3.1 production."
        )

    def segment_volume(self, *args: Any, **kwargs: Any) -> Tuple[Any, Any]:
        self.load_model()
        raise RuntimeError("Disabled in v3.1 production.")

    def unload_model(self) -> None:
        return None
