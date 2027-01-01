"""
Unified Interface for 3D CT Foundation Vision-Language Models (`pipeline/vlm/base.py`, v3.0).

Every VLM wrapper inherits `Base3DCTModel` enforcing:
  - Strict sequential VRAM lifecycle: `load() -> predict_volume() -> unload()`
  - Explicit CUDA cache clearing (`del self.model`, `gc.collect()`, `torch.cuda.empty_cache()`)
  - Structured `VLMVolumePrediction` output with real latency, VRAM telemetry, and graceful
    `SKIPPED_*` statuses when optional dependencies or gated checkpoints are absent.
"""

from __future__ import annotations

import gc
from abc import ABC, abstractmethod
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass(frozen=True)
class VLMVolumePrediction:
    """Standardized 3D CT VLM prediction output across MedGemma 2, Merlin, and Pillar0-HeadCT."""

    model_name: str
    model_id: str
    status: str  # "COMPLETED", "SKIPPED_ROUTING", "SKIPPED_NOT_INSTALLED", "SKIPPED_WEIGHTS", "FAILED"
    findings: List[str] = field(default_factory=list)
    narrative_report: str = ""
    phenotype_scores: Dict[str, float] = field(default_factory=dict)
    thinking_trace: Optional[str] = None
    latency_sec: Optional[float] = None
    peak_vram_mb: Optional[float] = None
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def release_cuda_memory() -> None:
    """Force garbage collection and synchronize/empty PyTorch CUDA caches."""
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
    except ImportError:
        pass


def current_peak_vram_mb() -> Optional[float]:
    """Return peak CUDA allocated memory in MB if CUDA is active."""
    try:
        import torch

        if torch.cuda.is_available():
            return round(torch.cuda.max_memory_allocated(0) / (1024 ** 2), 2)
    except Exception:
        pass
    return None


class Base3DCTModel(ABC):
    """Abstract base class for sequential VRAM-safe 3D CT VLM wrappers."""

    def __init__(self, model_id: str, device: Optional[str] = None) -> None:
        self.model_id = model_id
        self.device = device or "cuda"
        self.model: Any = None
        self.processor: Any = None

    @abstractmethod
    def load(self) -> None:
        """Load model weights and processor onto target device."""

    @abstractmethod
    def predict_volume(
        self,
        volume_path_or_array: Any,
        clinical_indication: str = "",
        context: Optional[Dict[str, Any]] = None,
    ) -> VLMVolumePrediction:
        """Run inference over a 3D CT volume and return a structured `VLMVolumePrediction`."""

    def unload(self) -> None:
        """Delete loaded model & processor objects and clear CUDA VRAM."""
        if self.model is not None:
            del self.model
            self.model = None
        if self.processor is not None:
            del self.processor
            self.processor = None
        release_cuda_memory()

    @staticmethod
    def resolve_local_or_hf_source(model_id: str, local_dir: Optional[str | Path] = None) -> str:
        """Prefer a populated local directory over remote HF hub download."""
        if local_dir is not None:
            p = Path(local_dir).expanduser().resolve()
            if p.is_dir() and any(p.iterdir()):
                return str(p)
        return model_id
