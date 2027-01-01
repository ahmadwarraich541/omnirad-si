"""
Module 1 Adult Non-Contrast Head CT Triage Adapter: YalaLab Pillar0-HeadCT (`pipeline/vlm/pillar0_adapter.py`, v3.1).

Wraps `YalaLab/Pillar0-HeadCT` (ECL-2.0) in sequential VRAM-safe `load() -> predict_volume() -> unload()`
fashion for whole-volume 3D head CT triage probabilities:
  - `ich_probability` (intracranial hemorrhage)
  - `midline_shift_probability`
  - `mass_effect_probability`
  - `hydrocephalus_probability`

Also provides `compute_head_ich_triage_priority(...)` outputting explicit CADt worklist priority:
  `STAT_SUSPECTED_ICH`, `ROUTINE_NO_ICH_DETECTED`, or `REJECTED_OOD`.
"""

from __future__ import annotations

import importlib.util
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

from pipeline.vlm.base import Base3DCTModel, VLMVolumePrediction, current_peak_vram_mb


HEAD_CT_FINDING_HEADS = (
    "ich_probability",
    "midline_shift_probability",
    "mass_effect_probability",
    "hydrocephalus_probability",
)


def compute_head_ich_triage_priority(
    pillar0_scores: Optional[Dict[str, float]] = None,
    nnunet_metrics: Optional[Dict[str, Any]] = None,
    ood_passed: bool = True,
    ich_threshold_pct: float = 50.0,
) -> str:
    """
    Determine Module 1 CADt worklist priority deterministically:
      - `REJECTED_OOD`: failed pre-inference OOD gate
      - `STAT_SUSPECTED_ICH`: Pillar0 `ich_probability >= 50%` OR segmented ICH bleed > 0.30 cc
      - `ROUTINE_NO_ICH_DETECTED`: negative across active detectors
    """
    if not ood_passed:
        return "REJECTED_OOD"

    scores = pillar0_scores or {}
    ich_pct = float(scores.get("ich_probability") or 0.0)
    seg_detected = bool((nnunet_metrics or {}).get("detected", False))
    seg_vol = float((nnunet_metrics or {}).get("volume_cc") or 0.0)

    if ich_pct >= float(ich_threshold_pct) or (seg_detected and seg_vol >= 0.30):
        return "STAT_SUSPECTED_ICH"
    return "ROUTINE_NO_ICH_DETECTED"


class Pillar0HeadCTAdapter(Base3DCTModel):
    """Sequential VRAM-safe wrapper for `YalaLab/Pillar0-HeadCT` (ECL-2.0)."""

    def __init__(
        self,
        model_id: str = "YalaLab/Pillar0-HeadCT",
        local_dir: Optional[str | Path] = None,
    ) -> None:
        super().__init__(model_id=model_id, device="cuda")
        self.local_dir = Path(local_dir) if local_dir else None
        self.active_source = self.resolve_local_or_hf_source(model_id, local_dir)

    def _has_local_weights(self) -> bool:
        if self.local_dir is None or not self.local_dir.is_dir():
            return False
        return any(self.local_dir.iterdir())

    def load(self) -> None:
        if importlib.util.find_spec("transformers") is None or importlib.util.find_spec("torch") is None:
            raise RuntimeError("`torch` and `transformers` are required to load `YalaLab/Pillar0-HeadCT`.")
        import torch
        from transformers import AutoModel

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required for Pillar0-HeadCT 3D inference.")

        src = self.resolve_local_or_hf_source(self.model_id, self.local_dir)
        is_local = Path(src).is_dir()
        if not is_local and not self._has_local_weights():
            # Allow remote HF resolution if cached in HF_HOME, else raise clean skip message
            self.model = AutoModel.from_pretrained(src, trust_remote_code=True, local_files_only=True).to("cuda").eval()
        else:
            self.model = AutoModel.from_pretrained(src, trust_remote_code=True, local_files_only=is_local).to("cuda").eval()
        self.active_source = src

    def predict_volume(
        self,
        volume_path_or_array: Any,
        clinical_indication: str = "",
        context: Optional[Dict[str, Any]] = None,
    ) -> VLMVolumePrediction:
        t0 = time.perf_counter()
        try:
            if self.model is None:
                self.load()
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

            # Head CT canonical normalization: [0, 100] + subdural [-20, 180] clipped [-100, 400] -> [0, 1]
            vol_norm = np.clip((vol + 100.0) / 500.0, 0.0, 1.0)
            t5d = torch.from_numpy(vol_norm)[None, None, ...].to("cuda")
            t5d = F.interpolate(t5d, size=(64, 224, 224), mode="trilinear", align_corners=False)

            with torch.inference_mode():
                out = self.model(t5d)
            logits = out.logits if hasattr(out, "logits") else (out[0] if isinstance(out, (tuple, list)) else out)
            probs = torch.sigmoid(logits.float()).detach().cpu().numpy().reshape(-1)

            scores: Dict[str, float] = {}
            findings: List[str] = []
            for idx, head_name in enumerate(HEAD_CT_FINDING_HEADS):
                if idx < probs.shape[0]:
                    pct = round(float(probs[idx]) * 100.0, 2)
                    scores[head_name] = pct
                    if pct >= 50.0:
                        findings.append(f"{head_name}: {pct:.1f}%")

            del t5d, out, logits
            return VLMVolumePrediction(
                model_name="YalaLab Pillar0-HeadCT (ECL-2.0)",
                model_id=self.active_source,
                status="COMPLETED",
                findings=findings,
                narrative_report="; ".join(findings) if findings else "No high-probability Pillar0 head CT triage flags.",
                phenotype_scores=scores,
                latency_sec=round(time.perf_counter() - t0, 3),
                peak_vram_mb=current_peak_vram_mb(),
            )
        except Exception as exc:
            return VLMVolumePrediction(
                model_name="YalaLab Pillar0-HeadCT (ECL-2.0)",
                model_id=self.model_id,
                status="SKIPPED_WEIGHTS",
                error=(
                    f"{type(exc).__name__}: {exc}. "
                    f"1-time download: `huggingface-cli download {self.model_id} --local-dir weights/pillar0_head_ct`"
                ),
                latency_sec=round(time.perf_counter() - t0, 3),
            )
        finally:
            self.unload()
