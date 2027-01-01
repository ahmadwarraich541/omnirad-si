"""Unified Commercial-Clean 3D CT Foundation Model Suite (`pipeline/vlm`, v3.1)."""

from .base import Base3DCTModel, VLMVolumePrediction, release_cuda_memory
from .medgemma2_vlm import (
    MedGemma2VLM,
    build_candidate_verifier_prompt,
    build_medgemma2_multimodal_messages,
    encode_abdomen_ct_slice_medgemma2_rgb,
    encode_ct_slice_medgemma2_rgb,
    encode_head_ct_slice_medgemma2_rgb,
    install_vision_tower_microbatching,
    load_vlm_ceiling_spec,
    offload_unused_audio_tower,
    parse_candidate_verification_output,
    select_prioritized_z_indices,
    select_vision_chunk_size,
    strip_thinking_channel,
)
from .merlin_3d import Merlin3DModel
from .pillar0_adapter import Pillar0HeadCTAdapter, compute_head_ich_triage_priority

__all__ = [
    "Base3DCTModel",
    "MedGemma2VLM",
    "Merlin3DModel",
    "Pillar0HeadCTAdapter",
    "VLMVolumePrediction",
    "build_candidate_verifier_prompt",
    "build_medgemma2_multimodal_messages",
    "compute_head_ich_triage_priority",
    "encode_abdomen_ct_slice_medgemma2_rgb",
    "encode_ct_slice_medgemma2_rgb",
    "encode_head_ct_slice_medgemma2_rgb",
    "install_vision_tower_microbatching",
    "load_vlm_ceiling_spec",
    "offload_unused_audio_tower",
    "parse_candidate_verification_output",
    "release_cuda_memory",
    "select_prioritized_z_indices",
    "select_vision_chunk_size",
    "strip_thinking_channel",
]
