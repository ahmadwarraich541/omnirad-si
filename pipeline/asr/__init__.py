"""Lazy-loaded ASR dictation subpackage (`pipeline/asr`, v4.1 Sprint 6)."""

from .medasr_adapter import (
    DEFAULT_MEDASR_MODEL_ID,
    DictationResult,
    MedASRDictationAdapter,
    check_dictation_numeric_advisories,
    transcribe_dictation_audio,
)

__all__ = [
    "DEFAULT_MEDASR_MODEL_ID",
    "DictationResult",
    "MedASRDictationAdapter",
    "check_dictation_numeric_advisories",
    "transcribe_dictation_audio",
]
