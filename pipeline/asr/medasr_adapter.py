"""
MedASR Voice Dictation Adapter (`pipeline/asr/medasr_adapter.py`, v4.1 Sprint 6).

Zero-overhead lazy adapter for radiologist voice dictation:
  - Heavy audio/ASR libraries (`torch`, `transformers`, `soundfile`, `torchaudio`, `librosa`)
    are lazily imported ONLY inside `load()` / `_decode_audio()` when transcription runs.
  - Executes strictly after MedGemma 2 VLM unloads + `reclaim_stage_memory()`.
  - Missing weights, missing audio decoder libraries, or missing audio files degrade gracefully
    to `UnableToAssessFlag(reason_code="MODEL_WEIGHTS_UNAVAILABLE")` without crashing.
  - Strict measurement isolation: dictation NEVER mutates deterministic 3D measurements; any
    mismatch between dictated sizes and verified 3D metrics is emitted as an explicit advisory.
"""

from __future__ import annotations

import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from pipeline.resource_guard import reclaim_stage_memory, stage_resource_monitor
from pipeline.schemas import UnableToAssessFlag


DEFAULT_MEDASR_MODEL_ID = "google/medasr"

_DICTATED_MEASUREMENT_RE = re.compile(
    r"(?<![A-Za-z0-9.])([+-]?\d+(?:\.\d+)?)\s*(mm|cm|cc|mL|ml|HU|hu)(?![A-Za-z])"
)


@dataclass
class DictationResult:
    """Structured result for radiologist voice dictation transcription."""

    status: str  # "COMPLETED" | "UNABLE_TO_ASSESS" | "ERROR"
    model_id: str
    transcript_text: str = ""
    language: str = "en"
    latency_sec: float = 0.0
    numeric_mismatch_advisories: List[Dict[str, Any]] = field(default_factory=list)
    unable_to_assess: List[Dict[str, Any]] = field(default_factory=list)
    audio_path: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _canonical_unit(raw_unit: str) -> str:
    u = raw_unit.strip().lower()
    if u == "cm":
        return "cm"
    if u == "mm":
        return "mm"
    if u in {"cc", "ml"}:
        return "cc"
    if u == "hu":
        return "hu"
    return u


def _collect_verified_metrics_by_unit(
    obj: Any,
    out: Dict[str, List[float]],
    parent_key: str = "",
) -> None:
    """Recursively harvest verified deterministic `mm`, `cc`, and `hu` measurements (read-only)."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            kl = str(k).lower()
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                val = float(v)
                if kl.endswith("_mm") or "diameter_mm" in kl or "shift_mm" in kl:
                    out["mm"].append(val)
                elif kl.endswith("_cc") or "volume_cc" in kl:
                    out["cc"].append(val)
                elif kl.endswith("_hu") or "mean_hu" in kl or "median_hu" in kl:
                    out["hu"].append(val)
            else:
                _collect_verified_metrics_by_unit(v, out, parent_key=kl)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _collect_verified_metrics_by_unit(item, out, parent_key=parent_key)


def check_dictation_numeric_advisories(
    transcript_text: str,
    structured_metrics: Optional[Dict[str, Any]],
    tolerance_mm: float = 1.0,
    tolerance_cc: float = 0.5,
    tolerance_hu: float = 5.0,
) -> List[Dict[str, Any]]:
    """
    Compare measurements spoken in a radiologist dictation transcript against verified
    deterministic 3D metrics WITHOUT ever mutating `structured_metrics`.

    Returns advisory dicts for every dictated measurement that lacks a verified match
    within unit tolerance.
    """
    if not transcript_text or not isinstance(structured_metrics, dict):
        return []

    verified: Dict[str, List[float]] = {"mm": [], "cc": [], "hu": []}
    _collect_verified_metrics_by_unit(structured_metrics, verified)

    advisories: List[Dict[str, Any]] = []
    for match in _DICTATED_MEASUREMENT_RE.finditer(transcript_text):
        raw_val = float(match.group(1))
        unit = _canonical_unit(match.group(2))
        token = match.group(0).strip()

        if unit == "cm":
            compare_unit = "mm"
            compare_val = raw_val * 10.0
            tol = tolerance_mm
        elif unit == "mm":
            compare_unit = "mm"
            compare_val = raw_val
            tol = tolerance_mm
        elif unit == "cc":
            compare_unit = "cc"
            compare_val = raw_val
            tol = tolerance_cc
        else:
            compare_unit = "hu"
            compare_val = raw_val
            tol = tolerance_hu

        pool = verified.get(compare_unit, [])
        if not pool:
            advisories.append({
                "dictated_token": token,
                "dictated_value": raw_val,
                "dictated_unit": unit,
                "compared_unit": compare_unit,
                "nearest_verified_value": None,
                "delta": None,
                "advisory": (
                    f"Dictated value '{token}' has no matching verified 3D {compare_unit.upper()} "
                    "measurement; verify against source CT before sign-off."
                ),
            })
            continue

        nearest = min(pool, key=lambda v: abs(v - compare_val))
        delta = round(compare_val - nearest, 3)
        if abs(delta) > tol:
            advisories.append({
                "dictated_token": token,
                "dictated_value": raw_val,
                "dictated_unit": unit,
                "compared_unit": compare_unit,
                "nearest_verified_value": round(nearest, 3),
                "delta": delta,
                "advisory": (
                    f"Dictated value '{token}' ({compare_val:.1f} {compare_unit}) differs from "
                    f"nearest verified 3D measurement ({nearest:.1f} {compare_unit}, delta {delta:+.1f} {compare_unit}). "
                    "Deterministic 3D measurements were NOT overwritten; verify manually."
                ),
            })

    return advisories


def _decode_audio_lazy(audio_path: Path) -> Tuple[Any, int]:
    """Lazily import available audio decoding libraries (`soundfile` -> `torchaudio` -> `librosa`)."""
    errors: List[str] = []
    try:
        import soundfile as sf  # type: ignore

        data, sr = sf.read(str(audio_path), dtype="float32")
        if hasattr(data, "ndim") and data.ndim > 1:
            data = data.mean(axis=1)
        return data, int(sr)
    except Exception as exc:
        errors.append(f"soundfile: {type(exc).__name__}")

    try:
        import torchaudio  # type: ignore

        waveform, sr = torchaudio.load(str(audio_path))
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        return waveform.squeeze(0).cpu().numpy(), int(sr)
    except Exception as exc:
        errors.append(f"torchaudio: {type(exc).__name__}")

    try:
        import librosa  # type: ignore

        data, sr = librosa.load(str(audio_path), sr=16000, mono=True)
        return data, int(sr)
    except Exception as exc:
        errors.append(f"librosa: {type(exc).__name__}")

    raise ImportError(f"No audio decoder library available ({', '.join(errors)}).")


class MedASRDictationAdapter:
    """Sequential, lazy-loaded wrapper for radiologist English voice dictation (MedASR)."""

    def __init__(
        self,
        model_id: str = DEFAULT_MEDASR_MODEL_ID,
        local_dir: Optional[str | Path] = None,
        transcribe_fn: Optional[Callable[[Path], str]] = None,
    ) -> None:
        self.model_id = str(model_id or DEFAULT_MEDASR_MODEL_ID)
        self.local_dir = Path(local_dir) if local_dir else None
        self._transcribe_fn = transcribe_fn
        self._pipe: Any = None
        self._loaded_source: str = self.model_id

    def _resolve_weights_source(self) -> Optional[str]:
        if self.local_dir is not None and self.local_dir.is_dir():
            return str(self.local_dir)
        # Do not attempt remote network downloads automatically when offline/uninstalled
        return None

    def load(self) -> None:
        """Lazily load `transformers` ASR pipeline strictly when real weights exist locally."""
        if self._transcribe_fn is not None or self._pipe is not None:
            return
        src = self._resolve_weights_source()
        if src is None:
            raise FileNotFoundError(
                f"Local MedASR weights directory not available for '{self.model_id}'."
            )
        import torch  # lazy import
        from transformers import pipeline as hf_pipeline  # lazy import

        device = 0 if torch.cuda.is_available() else -1
        self._pipe = hf_pipeline(
            task="automatic-speech-recognition",
            model=src,
            device=device,
        )
        self._loaded_source = src

    def unload(self) -> None:
        """Release ASR model and clear memory pools."""
        if self._pipe is not None:
            del self._pipe
            self._pipe = None
        reclaim_stage_memory()

    def transcribe(
        self,
        audio_path: str | Path,
        structured_metrics: Optional[Dict[str, Any]] = None,
        audit_bucket: Optional[List[Dict[str, Any]]] = None,
        region: str = "abdomen",
    ) -> DictationResult:
        """
        Transcribe a dictation clip strictly inside `stage_resource_monitor("medasr_dictation")`
        and guaranteed `finally: unload() + reclaim_stage_memory()`.
        """
        ap = Path(audio_path)
        t0 = time.perf_counter()
        with stage_resource_monitor("medasr_dictation", audit_bucket=audit_bucket):
            try:
                if self._transcribe_fn is not None:
                    transcript = str(self._transcribe_fn(ap) or "").strip()
                    advisories = check_dictation_numeric_advisories(transcript, structured_metrics)
                    return DictationResult(
                        status="COMPLETED",
                        model_id=self._loaded_source,
                        transcript_text=transcript,
                        language="en",
                        latency_sec=round(max(0.0, time.perf_counter() - t0), 4),
                        numeric_mismatch_advisories=advisories,
                        unable_to_assess=[],
                        audio_path=str(ap),
                    )

                if not ap.is_file():
                    flag = UnableToAssessFlag(
                        region=region,
                        reason_code="MODEL_WEIGHTS_UNAVAILABLE",
                        detail=f"Dictation audio file not found: {ap}",
                        affected_findings=["radiologist_dictation_transcript"],
                        mitigation_note="Verify --dictation-audio path or enter addendum manually.",
                    )
                    return DictationResult(
                        status="UNABLE_TO_ASSESS",
                        model_id=self.model_id,
                        latency_sec=round(max(0.0, time.perf_counter() - t0), 4),
                        unable_to_assess=[flag.to_dict()],
                        audio_path=str(ap),
                    )

                try:
                    self.load()
                    audio_array, sample_rate = _decode_audio_lazy(ap)
                except (FileNotFoundError, ImportError, OSError) as exc:
                    flag = UnableToAssessFlag(
                        region=region,
                        reason_code="MODEL_WEIGHTS_UNAVAILABLE",
                        detail=f"MedASR dictation unavailable ({type(exc).__name__}: {exc})",
                        affected_findings=["radiologist_dictation_transcript"],
                        mitigation_note=(
                            "Install local MedASR weights plus soundfile/torchaudio/librosa to enable voice addendum."
                        ),
                    )
                    return DictationResult(
                        status="UNABLE_TO_ASSESS",
                        model_id=self.model_id,
                        latency_sec=round(max(0.0, time.perf_counter() - t0), 4),
                        unable_to_assess=[flag.to_dict()],
                        audio_path=str(ap),
                    )

                raw_out = self._pipe({"array": audio_array, "sampling_rate": sample_rate})
                transcript = str(
                    raw_out.get("text", "") if isinstance(raw_out, dict) else raw_out
                ).strip()
                advisories = check_dictation_numeric_advisories(transcript, structured_metrics)
                return DictationResult(
                    status="COMPLETED",
                    model_id=self._loaded_source,
                    transcript_text=transcript,
                    language="en",
                    latency_sec=round(max(0.0, time.perf_counter() - t0), 4),
                    numeric_mismatch_advisories=advisories,
                    unable_to_assess=[],
                    audio_path=str(ap),
                )
            finally:
                self.unload()


def transcribe_dictation_audio(
    audio_path: str | Path,
    structured_metrics: Optional[Dict[str, Any]] = None,
    local_dir: Optional[str | Path] = None,
    model_id: str = DEFAULT_MEDASR_MODEL_ID,
    audit_bucket: Optional[List[Dict[str, Any]]] = None,
    transcribe_fn: Optional[Callable[[Path], str]] = None,
    region: str = "abdomen",
) -> DictationResult:
    """Convenience one-shot wrapper executing `MedASRDictationAdapter.transcribe(...)`."""
    adapter = MedASRDictationAdapter(
        model_id=model_id,
        local_dir=local_dir,
        transcribe_fn=transcribe_fn,
    )
    return adapter.transcribe(
        audio_path=audio_path,
        structured_metrics=structured_metrics,
        audit_bucket=audit_bucket,
        region=region,
    )
