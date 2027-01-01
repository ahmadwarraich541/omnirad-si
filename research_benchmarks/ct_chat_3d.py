"""
Quarantined Research Benchmark: CT-CHAT / CT-CLIP (`research_benchmarks/ct_chat_3d.py`).
`PRODUCTION_DISABLED = True` — NEVER imported by `pipeline/run_end_to_end.py`.
"""

from __future__ import annotations

import importlib.util
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from pipeline.vlm.base import Base3DCTModel, VLMVolumePrediction, current_peak_vram_mb

PRODUCTION_DISABLED = True

CHEST_ZERO_SHOT_PROMPTS: List[str] = [
    "Pulmonary nodule or mass",
    "Pulmonary consolidation",
    "Cavitary lung lesion",
    "Pleural effusion",
    "Mediastinal or hilar lymphadenopathy",
]


def should_run_ct_chat(region: str, lung_volume_cc: Optional[float] = None) -> bool:
    """Research benchmark helper: only run on thoracic / chest CT volumes."""
    reg = str(region or "abdomen").strip().lower()
    if reg in {"chest", "chest_abdomen", "whole_body"}:
        return True
    return lung_volume_cc is not None and float(lung_volume_cc) > 800.0


class CTChat3DModel(Base3DCTModel):
    """Research-only benchmark wrapper for CT-CLIP / CT-CHAT (disabled in clinical production)."""

    def __init__(self, model_id: str = "ibrahimethemhamamci/CT-CLIP") -> None:
        super().__init__(model_id=model_id, device="cuda")

    @staticmethod
    def is_installed() -> bool:
        return (
            importlib.util.find_spec("ct_clip") is not None
            or importlib.util.find_spec("transformer_maskgit") is not None
        )

    def load(self) -> None:
        if not self.is_installed():
            raise RuntimeError("`CT-CLIP` (`ct_clip`) is not installed.")
        import torch
        from transformers import AutoModel, AutoTokenizer

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required.")
        self.processor = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=True)
        self.model = AutoModel.from_pretrained(self.model_id, trust_remote_code=True).to("cuda").eval()

    def predict_volume(
        self,
        volume_path_or_array: Any,
        clinical_indication: str = "",
        context: Optional[Dict[str, Any]] = None,
    ) -> VLMVolumePrediction:
        t0 = time.perf_counter()
        ctx = context or {}
        if not should_run_ct_chat(str(ctx.get("region") or "abdomen"), ctx.get("lung_volume_cc")):
            return VLMVolumePrediction(
                model_name="CT-CHAT (Research Only)",
                model_id=self.model_id,
                status="SKIPPED_ROUTING",
                error="Routed off for pure abdominal scan.",
                latency_sec=round(time.perf_counter() - t0, 3),
            )
        if not self.is_installed():
            return VLMVolumePrediction(
                model_name="CT-CHAT (Research Only)",
                model_id=self.model_id,
                status="SKIPPED_NOT_INSTALLED",
                error="CT-CLIP not installed.",
                latency_sec=round(time.perf_counter() - t0, 3),
            )
        try:
            import numpy as np
            import torch
            import torch.nn.functional as F

            if isinstance(volume_path_or_array, (str, Path)):
                import nibabel as nib

                vol = np.asarray(nib.load(str(volume_path_or_array)).dataobj, dtype=np.float32)
            else:
                vol = np.asarray(volume_path_or_array, dtype=np.float32)
            if vol.ndim == 4:
                vol = vol[..., 0]
            vol_norm = np.clip(vol, -1000.0, 1000.0) / 1000.0
            t5d = F.interpolate(torch.from_numpy(vol_norm)[None, None, ...].to("cuda"), size=(240, 256, 256), mode="trilinear", align_corners=False)
            if self.model is None:
                self.load()
            with torch.inference_mode():
                narrative = str(self.model.generate_report(t5d, prompt=clinical_indication)) if hasattr(self.model, "generate_report") else ""
            del t5d
            return VLMVolumePrediction(
                model_name="CT-CHAT (Research Only)",
                model_id=self.model_id,
                status="COMPLETED",
                narrative_report=narrative,
                latency_sec=round(time.perf_counter() - t0, 3),
                peak_vram_mb=current_peak_vram_mb(),
            )
        except Exception as exc:
            return VLMVolumePrediction(
                model_name="CT-CHAT (Research Only)",
                model_id=self.model_id,
                status="FAILED",
                error=f"{type(exc).__name__}: {exc}",
                latency_sec=round(time.perf_counter() - t0, 3),
            )
        finally:
            self.unload()
