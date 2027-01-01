"""
Stanford Merlin 3D Abdominal CT Foundation Model Wrapper (`pipeline/vlm/merlin_3d.py`, v3.0).

Integrates official `merlin-vlm` (`stanfordmimi/Merlin`, MIT) directly on the full 3D
CT volume (NO 2D slice slicing) for BOTH:
  - `Merlin(PhenotypeCls=True)` -> multi-organ abnormality probabilities
  - `Merlin(RadiologyReport=True)` -> independent 3D abdominal CT narrative report

Follows strict sequential VRAM lifecycle (`load -> predict_volume -> unload`).
"""

from __future__ import annotations

import importlib.util
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from pipeline.vlm.base import (
    Base3DCTModel,
    VLMVolumePrediction,
    current_peak_vram_mb,
    release_cuda_memory,
)


class Merlin3DModel(Base3DCTModel):
    """Unified `Base3DCTModel` wrapper for Stanford MIMI 3D CT Merlin (`stanfordmimi/Merlin`)."""

    def __init__(
        self,
        model_id: str = "stanfordmimi/Merlin",
        min_probability_pct: float = 20.0,
        top_k: int = 10,
        generate_report: bool = False,
    ) -> None:
        super().__init__(model_id=model_id, device="cuda")
        self.min_probability_pct = float(min_probability_pct)
        self.top_k = int(top_k)
        self.generate_report = bool(generate_report)
        self.report_model: Any = None

    @staticmethod
    def is_installed() -> bool:
        return importlib.util.find_spec("merlin") is not None

    def load(self) -> None:
        if not self.is_installed():
            raise RuntimeError("`merlin-vlm` package is not installed (`pip install merlin-vlm`).")
        import torch
        from merlin import Merlin

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required for Stanford Merlin 3D CT inference.")
        self.model = Merlin(PhenotypeCls=True).to("cuda").eval()

    def unload(self) -> None:
        if self.report_model is not None:
            del self.report_model
            self.report_model = None
        super().unload()

    def predict_volume(
        self,
        volume_path_or_array: Any,
        clinical_indication: str = "",
        context: Optional[Dict[str, Any]] = None,
    ) -> VLMVolumePrediction:
        t0 = time.perf_counter()
        if not self.is_installed():
            return VLMVolumePrediction(
                model_name="Stanford Merlin 3D CT",
                model_id=self.model_id,
                status="SKIPPED_NOT_INSTALLED",
                error="`merlin-vlm` is not installed (`pip install merlin-vlm`).",
                latency_sec=round(time.perf_counter() - t0, 3),
            )

        try:
            import numpy as np
            import torch
            import torch.nn.functional as F
            from merlin import Merlin

            if not torch.cuda.is_available():
                return VLMVolumePrediction(
                    model_name="Stanford Merlin 3D CT",
                    model_id=self.model_id,
                    status="FAILED",
                    error="CUDA GPU required for Merlin 3D inference.",
                    latency_sec=round(time.perf_counter() - t0, 3),
                )

            if isinstance(volume_path_or_array, (str, Path)):
                import nibabel as nib

                vol = np.asarray(nib.load(str(volume_path_or_array)).dataobj, dtype=np.float32)
            else:
                vol = np.asarray(volume_path_or_array, dtype=np.float32)
            if vol.ndim == 4:
                vol = vol[..., 0]

            vol_norm = np.clip((vol + 1000.0) / 2000.0, 0.0, 1.0)
            tensor_5d = torch.from_numpy(vol_norm)[None, None, ...].to("cuda")
            tensor_5d = F.interpolate(tensor_5d, size=(224, 224, 160), mode="trilinear", align_corners=False)

            if self.model is None:
                self.load()
            with torch.inference_mode():
                raw_out = self.model(tensor_5d)

            logits = raw_out[0] if isinstance(raw_out, (tuple, list)) else raw_out
            probs = torch.sigmoid(logits.float()).detach().cpu().numpy().reshape(-1)
            phenotype_names = getattr(self.model, "phenotype_names", None) or [
                f"Merlin_Phenotype_{i}" for i in range(probs.shape[0])
            ]

            scores: Dict[str, float] = {}
            findings: List[str] = []
            ranked = sorted(
                (
                    (str(phenotype_names[i]), round(float(probs[i] * 100.0), 2))
                    for i in range(min(len(phenotype_names), probs.shape[0]))
                    if float(probs[i] * 100.0) >= self.min_probability_pct
                ),
                key=lambda x: x[1],
                reverse=True,
            )[: self.top_k]
            for lbl, pct in ranked:
                scores[lbl] = pct
                findings.append(f"{lbl} ({pct:.1f}%)")

            narrative = ""
            if self.generate_report:
                # Sequentially swap PhenotypeCls head for RadiologyReport head to conserve VRAM
                del self.model
                self.model = None
                release_cuda_memory()
                try:
                    self.report_model = Merlin(RadiologyReport=True).to("cuda").eval()
                    with torch.inference_mode():
                        rep_out = self.report_model(tensor_5d)
                    if isinstance(rep_out, (list, tuple)) and rep_out:
                        narrative = str(rep_out[0])
                    elif isinstance(rep_out, str):
                        narrative = rep_out
                except Exception:
                    narrative = ""
                finally:
                    if self.report_model is not None:
                        del self.report_model
                        self.report_model = None
                        release_cuda_memory()

            del tensor_5d, raw_out, logits
            return VLMVolumePrediction(
                model_name="Stanford Merlin 3D CT",
                model_id=self.model_id,
                status="COMPLETED",
                findings=findings,
                narrative_report=narrative,
                phenotype_scores=scores,
                latency_sec=round(time.perf_counter() - t0, 3),
                peak_vram_mb=current_peak_vram_mb(),
            )
        except Exception as exc:
            return VLMVolumePrediction(
                model_name="Stanford Merlin 3D CT",
                model_id=self.model_id,
                status="FAILED",
                error=f"{type(exc).__name__}: {exc}",
                latency_sec=round(time.perf_counter() - t0, 3),
            )
        finally:
            self.unload()
