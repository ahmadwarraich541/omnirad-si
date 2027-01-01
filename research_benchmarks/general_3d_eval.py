"""
Quarantined Research Benchmark: Med3DVLM & M3D-LaMed (`research_benchmarks/general_3d_eval.py`).
`PRODUCTION_DISABLED = True` — NEVER imported by `pipeline/run_end_to_end.py`.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from pipeline.vlm.base import Base3DCTModel, VLMVolumePrediction, current_peak_vram_mb

PRODUCTION_DISABLED = True


def preprocess_med3dvlm_volume(volume_hu: Any, target_shape: Tuple[int, int, int] = (128, 256, 256)) -> Any:
    import numpy as np
    import torch
    import torch.nn.functional as F

    arr = np.asarray(volume_hu, dtype=np.float32)
    clipped = np.clip((arr + 1000.0) / 2000.0, 0.0, 1.0)
    out = F.interpolate(torch.from_numpy(clipped)[None, None, ...], size=target_shape, mode="trilinear", align_corners=False)
    return out[0, 0].numpy()


def preprocess_m3d_lamed_volume(volume_hu: Any, target_shape: Tuple[int, int, int] = (32, 256, 256)) -> Any:
    import numpy as np
    import torch
    import torch.nn.functional as F

    arr = np.asarray(volume_hu, dtype=np.float32)
    vmin, vmax = float(arr.min()), float(arr.max())
    norm = (arr - vmin) / max(vmax - vmin, 1e-6)
    out = F.interpolate(torch.from_numpy(norm)[None, None, ...], size=target_shape, mode="trilinear", align_corners=False)
    return out[0].numpy()


class Med3DVLMModel(Base3DCTModel):
    """Research-only benchmark adapter for MagicXin/Med3DVLM-Qwen-2.5-7B."""

    def __init__(self, model_id: str = "MagicXin/Med3DVLM-Qwen-2.5-7B") -> None:
        super().__init__(model_id=model_id, device="cuda")

    def load(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required.")
        self.processor = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="auto"
        ).eval()

    def predict_volume(
        self, volume_path_or_array: Any, clinical_indication: str = "", context: Optional[Dict[str, Any]] = None
    ) -> VLMVolumePrediction:
        t0 = time.perf_counter()
        try:
            if self.model is None:
                self.load()
            import numpy as np
            import torch

            vol = (
                np.asarray(__import__("nibabel").load(str(volume_path_or_array)).dataobj, dtype=np.float32)
                if isinstance(volume_path_or_array, (str, Path))
                else np.asarray(volume_path_or_array, dtype=np.float32)
            )
            vol_proc = preprocess_med3dvlm_volume(vol)
            prompt = f"Generate CT report. Indication: {clinical_indication or 'CT evaluation'}."
            with torch.inference_mode():
                narrative = str(self.model.chat(self.processor, vol_proc, prompt)) if hasattr(self.model, "chat") else ""
            return VLMVolumePrediction(
                model_name="Med3DVLM (Research Only)",
                model_id=self.model_id,
                status="COMPLETED",
                findings=[ln.strip("-* ").strip() for ln in narrative.splitlines() if ln.strip()][:10],
                narrative_report=narrative,
                latency_sec=round(time.perf_counter() - t0, 3),
                peak_vram_mb=current_peak_vram_mb(),
            )
        except Exception as exc:
            return VLMVolumePrediction(
                model_name="Med3DVLM (Research Only)",
                model_id=self.model_id,
                status="SKIPPED_WEIGHTS",
                error=f"{type(exc).__name__}: {exc}",
                latency_sec=round(time.perf_counter() - t0, 3),
            )
        finally:
            self.unload()


class M3DLaMedModel(Base3DCTModel):
    """Research-only benchmark adapter for GoodBaiBai88/M3D-LaMed-Llama-2-7B."""

    def __init__(self, model_id: str = "GoodBaiBai88/M3D-LaMed-Llama-2-7B") -> None:
        super().__init__(model_id=model_id, device="cuda")

    def load(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required.")
        self.processor = AutoTokenizer.from_pretrained(self.model_id, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_id, trust_remote_code=True, torch_dtype=torch.bfloat16, device_map="auto"
        ).eval()

    def predict_volume(
        self, volume_path_or_array: Any, clinical_indication: str = "", context: Optional[Dict[str, Any]] = None
    ) -> VLMVolumePrediction:
        t0 = time.perf_counter()
        try:
            if self.model is None:
                self.load()
            import numpy as np
            import torch

            vol = (
                np.asarray(__import__("nibabel").load(str(volume_path_or_array)).dataobj, dtype=np.float32)
                if isinstance(volume_path_or_array, (str, Path))
                else np.asarray(volume_path_or_array, dtype=np.float32)
            )
            vol_proc = preprocess_m3d_lamed_volume(vol)
            vol_t = torch.from_numpy(vol_proc[None, ...]).to(self.model.device, dtype=torch.bfloat16)
            prompt = f"<im_patch> Generate CT report. Indication: {clinical_indication or '3D CT scan'}."
            with torch.inference_mode():
                inputs = self.processor(prompt, return_tensors="pt").to(self.model.device)
                out = self.model.generate(**inputs, images=vol_t, max_new_tokens=768)
                narrative = self.processor.decode(out[0], skip_special_tokens=True)
            return VLMVolumePrediction(
                model_name="M3D-LaMed (Research Only)",
                model_id=self.model_id,
                status="COMPLETED",
                findings=[ln.strip("-* ").strip() for ln in narrative.splitlines() if ln.strip()][:10],
                narrative_report=narrative,
                latency_sec=round(time.perf_counter() - t0, 3),
                peak_vram_mb=current_peak_vram_mb(),
            )
        except Exception as exc:
            return VLMVolumePrediction(
                model_name="M3D-LaMed (Research Only)",
                model_id=self.model_id,
                status="SKIPPED_WEIGHTS",
                error=f"{type(exc).__name__}: {exc}",
                latency_sec=round(time.perf_counter() - t0, 3),
            )
        finally:
            self.unload()
