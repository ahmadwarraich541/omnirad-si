"""
MedGemma 2 E4B Volumetric CT VLM Wrapper (`pipeline/vlm/medgemma2_vlm.py`, v3.1).

Strictly Commercial-Clean, CT-Only, and English-Only:
  - Default model: `google/medgemma-2-E4B-it` (Gemma 4 backbone; loaded in 4-bit NF4 on
    15 GB Colab T4 ~4.5-5.5 GB VRAM, or BF16 / 4-bit on 24 GB hospital workstation).
  - Prefers local cached `weights/medgemma-2-E4B-it` directory when present.
  - Supports BOTH v3.1 clinical 3-window CT RGB normalizations:
      * **Module 1 Head Brain (`encode_head_ct_slice_medgemma2_rgb`):**
          R = Brain [0, 80] HU, G = Subdural [-20, 180] HU, B = Bone [-200, 1000] HU
      * **Module 2 Abdomen (`encode_ct_slice_medgemma2_rgb`):**
          R = Soft Tissue [-150, 250] HU, G = Lung [-1000, 400] HU, B = Bone [-200, 1000] HU
  - Strips `<|channel>thought...<channel|>` / `<unused94>...<unused95>` blocks cleanly into `audit_trace`.
  - Enforces strictly English radiologist-to-radiologist decision-support prompts.
"""

from __future__ import annotations

import ast
import ctypes
import dataclasses
import functools
import gc
import inspect
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from config.profiles import DEFAULT_MEDGEMMA2_E4B_MODEL_ID, get_compute_profile
from pipeline.schemas import CandidateFinding, CandidateVerificationResult
from pipeline.vlm.base import Base3DCTModel, VLMVolumePrediction, current_peak_vram_mb, release_cuda_memory


def _scale_hu_scalar(hu_val: float, hu_min: float, hu_max: float) -> int:
    if hu_val <= hu_min:
        return 0
    if hu_val >= hu_max:
        return 255
    scaled = ((hu_val - hu_min) / (hu_max - hu_min)) * 255.0
    return int(max(0, min(255, round(scaled))))


def encode_ct_slice_medgemma2_rgb(hu_slice_2d: Any) -> Any:
    """
    Abdominal/Thoracic CT 3-window HU RGB normalization:
      - Red channel   : Soft Tissue     [-150,  250] HU -> [0, 255]
      - Green channel : Lung / Air      [-1000, 400] HU -> [0, 255]
      - Blue channel  : Bone / Calc     [-200, 1000] HU -> [0, 255]
    Supports both NumPy 2D arrays and pure-Python nested 2D lists.
    """
    try:
        import numpy as np

        arr = np.asarray(hu_slice_2d, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D HU slice, got shape {arr.shape}.")

        def _norm_ch(lo: float, hi: float) -> Any:
            return np.round(np.clip((arr - lo) / (hi - lo), 0.0, 1.0) * 255.0).astype(np.uint8)

        return np.stack(
            [
                _norm_ch(-150.0, 250.0),
                _norm_ch(-1000.0, 400.0),
                _norm_ch(-200.0, 1000.0),
            ],
            axis=-1,
        )
    except ImportError:
        return [
            [
                [
                    _scale_hu_scalar(float(val), -150.0, 250.0),
                    _scale_hu_scalar(float(val), -1000.0, 400.0),
                    _scale_hu_scalar(float(val), -200.0, 1000.0),
                ]
                for val in row
            ]
            for row in hu_slice_2d
        ]


def encode_abdomen_ct_slice_medgemma2_rgb(hu_slice_2d: Any) -> Any:
    """
    Clinical High-Contrast Abdominal CT 3-window HU RGB normalization (v3.1.5):
      - Red channel   : Soft Tissue            (W:400, L:50  -> [-150, 250] HU)
      - Green channel : Dedicated Liver Window (W:150, L:30  -> [ -45, 105] HU)
      - Blue channel  : Narrow Portal-Venous   (W:250, L:60  -> [ -65, 185] HU)
    Supports both NumPy 2D arrays and pure-Python nested 2D lists.
    """
    try:
        import numpy as np

        arr = np.asarray(hu_slice_2d, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D HU slice, got shape {arr.shape}.")

        def _norm_ch(lo: float, hi: float) -> Any:
            return np.round(np.clip((arr - lo) / (hi - lo), 0.0, 1.0) * 255.0).astype(np.uint8)

        return np.stack(
            [
                _norm_ch(-150.0, 250.0),
                _norm_ch(-45.0, 105.0),
                _norm_ch(-65.0, 185.0),
            ],
            axis=-1,
        )
    except ImportError:
        return [
            [
                [
                    _scale_hu_scalar(float(val), -150.0, 250.0),
                    _scale_hu_scalar(float(val), -45.0, 105.0),
                    _scale_hu_scalar(float(val), -65.0, 185.0),
                ]
                for val in row
            ]
            for row in hu_slice_2d
        ]


def select_prioritized_z_indices(
    nz: int,
    max_slices: int = 24,
    priority_z_indices: Optional[Sequence[int]] = None,
    organ_z_bounds: Optional[Tuple[int, int]] = None,
    secondary_z_bounds: Optional[Tuple[int, int]] = None,
) -> List[int]:
    """
    Select up to `min(nz, max_slices)` ordered axial Z indices across `[0, nz - 1]`:
      1. Guarantee inclusion of `priority_z_indices` (e.g., detected focal hepatic lesion peak Z slices).
      2. Reserve up to ~1/3 of the slice budget equidistantly across `organ_z_bounds` (liver Z range).
      3. Fill remaining slots equidistantly across the full 3D scan volume `[0, nz - 1]`.
    """
    if nz <= 0 or max_slices <= 0:
        return []
    target_n = min(int(nz), int(max_slices))
    if nz <= target_n:
        return list(range(int(nz)))

    selected: List[int] = []
    seen = set()

    def _add(z: int) -> None:
        zc = max(0, min(int(nz) - 1, int(z)))
        if zc not in seen and len(selected) < target_n:
            seen.add(zc)
            selected.append(zc)

    def _equidistant(start: int, end: int, count: int) -> List[int]:
        if count <= 0 or end < start:
            return []
        if count == 1:
            return [int(round((start + end) / 2.0))]
        return [
            int(round(start + i * (end - start) / float(count - 1)))
            for i in range(count)
        ]

    for pz in priority_z_indices or []:
        _add(int(pz))

    if secondary_z_bounds is not None and len(secondary_z_bounds) >= 2 and len(selected) < target_n:
        s0 = max(0, min(int(nz) - 1, int(secondary_z_bounds[0])))
        s1 = max(s0, min(int(nz) - 1, int(secondary_z_bounds[1])))
        sec_budget = max(2, target_n // 3)
        for sz in _equidistant(s0, s1, sec_budget):
            _add(sz)

    if organ_z_bounds is not None and len(organ_z_bounds) >= 2 and len(selected) < target_n:
        z0 = max(0, min(int(nz) - 1, int(organ_z_bounds[0])))
        z1 = max(z0, min(int(nz) - 1, int(organ_z_bounds[1])))
        organ_budget = max(1, target_n // 4) if secondary_z_bounds is not None else max(1, target_n // 3)
        for oz in _equidistant(z0, z1, organ_budget):
            _add(oz)

    remaining = target_n - len(selected)
    if remaining > 0:
        # Sample oversampled equidistant grid first so collisions never leave fewer than target_n slices
        for cand_count in (target_n, min(nz, target_n * 2), nz):
            for gz in _equidistant(0, nz - 1, cand_count):
                _add(gz)
                if len(selected) >= target_n:
                    break
            if len(selected) >= target_n:
                break

    return sorted(selected)


def encode_head_ct_slice_medgemma2_rgb(hu_slice_2d: Any) -> Any:
    """
    Module 1 Head CT (Brain/ICH) 3-window HU RGB normalization:
      - Red channel   : Brain parenchyma / acute blood  [0,    80] HU -> [0, 255]
      - Green channel : Subdural / wide blood window    [-20,  180] HU -> [0, 255]
      - Blue channel  : Calvarial bone / skull base     [-200, 1000] HU -> [0, 255]
    Supports both NumPy 2D arrays and pure-Python nested 2D lists.
    """
    try:
        import numpy as np

        arr = np.asarray(hu_slice_2d, dtype=np.float32)
        if arr.ndim != 2:
            raise ValueError(f"Expected 2D HU slice, got shape {arr.shape}.")

        def _norm_ch(lo: float, hi: float) -> Any:
            return np.round(np.clip((arr - lo) / (hi - lo), 0.0, 1.0) * 255.0).astype(np.uint8)

        return np.stack(
            [
                _norm_ch(0.0, 80.0),
                _norm_ch(-20.0, 180.0),
                _norm_ch(-200.0, 1000.0),
            ],
            axis=-1,
        )
    except ImportError:
        return [
            [
                [
                    _scale_hu_scalar(float(val), 0.0, 80.0),
                    _scale_hu_scalar(float(val), -20.0, 180.0),
                    _scale_hu_scalar(float(val), -200.0, 1000.0),
                ]
                for val in row
            ]
            for row in hu_slice_2d
        ]


def strip_thinking_channel(raw_text: str) -> Tuple[str, Optional[str]]:
    """Strip MedGemma 2 `<|channel>thought...<channel|>`, `<unused94>...<unused95>`, and `<thought>/<think>` blocks."""
    if not isinstance(raw_text, str):
        return "", None
    traces: List[str] = []
    cleaned = raw_text

    # 1. Strip closed thought blocks FIRST so JSON examples inside thoughts never leak out
    closed_patterns = (
        r"<\|channel>\s*thought\b(.*?)<channel\|>",
        r"<unused94>\s*(?:thought\b)?(.*?)<unused95>",
        r"<thought>(.*?)</thought>",
        r"<think>(.*?)</think>",
    )
    for pattern in closed_patterns:
        matches = re.findall(pattern, cleaned, flags=re.DOTALL | re.IGNORECASE)
        for m in matches:
            m_clean = m.strip()
            if m_clean:
                traces.append(m_clean)
        cleaned = re.sub(pattern, "", cleaned, flags=re.DOTALL | re.IGNORECASE)

    # 2. Only AFTER closed blocks are removed, strip unclosed/truncated thought blocks
    unclosed_patterns = (
        r"<\|channel>\s*thought\b(.*)\Z",
        r"<unused94>\s*(?:thought\b)?(.*)\Z",
        r"<thought>(.*)\Z",
        r"<think>(.*)\Z",
    )
    for pattern in unclosed_patterns:
        matches = re.findall(pattern, cleaned, flags=re.DOTALL | re.IGNORECASE)
        for m in matches:
            m_clean = m.strip()
            if m_clean:
                traces.append(m_clean)
        cleaned = re.sub(pattern, "", cleaned, flags=re.DOTALL | re.IGNORECASE)

    for tok in (
        "<|channel>",
        "<channel|>",
        "<unused94>",
        "<unused95>",
        "<unused94>thought",
        "<thought>",
        "</thought>",
        "<think>",
        "</think>",
    ):
        cleaned = cleaned.replace(tok, "")

    return cleaned.strip(), ("\n---\n".join(traces) if traces else None)


def build_medgemma2_multimodal_messages(
    slice_images_and_labels: Sequence[Tuple[Any, str]],
    prompt_text: str,
    max_soft_tokens: int = 70,
    anatomical_context: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Construct image-before-text MedGemma 2 messages with anatomical & bladder-vs-ascites guardrails."""
    content_blocks: List[Dict[str, Any]] = []
    for img, slice_lbl in slice_images_and_labels:
        content_blocks.append({"type": "text", "text": f"[{slice_lbl}]"})
        content_blocks.append({"type": "image", "image": img})

    ctx = anatomical_context or {}
    phase = ctx.get("detected_contrast_phase", "indeterminate")
    bladder_ctx = ctx.get("urinary_bladder_context") or {}
    ctx_lines = [
        "Language: English ONLY (radiologist-to-radiologist decision-support draft).",
        f"CT Contrast Phase: {phase}.",
    ]
    if bladder_ctx.get("detected"):
        ctx_lines.append(
            f"ANATOMICAL GUARDRAIL: Urinary bladder is localized to Z={bladder_ctx.get('bladder_z_min')}.."
            f"{bladder_ctx.get('bladder_z_max')} (volume {bladder_ctx.get('volume_cc')} cc). "
            "Do NOT misclassify the normal urine-filled urinary bladder on pelvic slices as ascites."
        )
    if ctx.get("clinical_context_summary"):
        ctx_lines.append(f"Structured Clinical Context: {ctx['clinical_context_summary']}")
    if ctx.get("stage1_summary"):
        ctx_lines.append(f"Quantitative Atlas Summary: {ctx['stage1_summary']}")
    ctx_lines.append(f"(Visual budget target: max_soft_tokens={int(max_soft_tokens)} per slice.)")
    ctx_lines.append(prompt_text)

    content_blocks.append({"type": "text", "text": "\n".join(ctx_lines)})
    return [{"role": "user", "content": content_blocks}]


_BATCH_SLICE_KWARGS = frozenset(
    {
        "pixel_values",
        "pixel_position_ids",
        "image_position_ids",
        "attention_mask",
        "spatial_shapes",
        "image_grid_thw",
        "patch_attention_mask",
        "position_ids",
    }
)


def _get_process_rss_gb_local() -> float:
    """Return current process RSS in GiB without external dependencies."""
    if sys.platform.startswith("linux"):
        try:
            with open("/proc/self/status", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        parts = line.split()
                        if len(parts) >= 2:
                            return float(parts[1]) / (1024 ** 2)
        except Exception:
            pass
    elif sys.platform == "win32":
        try:
            class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_uint32),
                    ("PageFaultCount", ctypes.c_uint32),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = _PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(pmc)
            kernel32 = ctypes.windll.kernel32
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            handle = kernel32.GetCurrentProcess()
            get_pmi = ctypes.windll.psapi.GetProcessMemoryInfo
            get_pmi.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
            get_pmi.restype = ctypes.c_int
            if get_pmi(handle, ctypes.byref(pmc), pmc.cb):
                return float(pmc.WorkingSetSize) / (1024 ** 3)
        except Exception:
            pass
    return 0.0


def _log_medgemma2_loaded_memory(dtype_quant: str, vision_chunk_size: int) -> Dict[str, Any]:
    """Log live CPU RSS and GPU VRAM immediately after MedGemma 2 load before generate()."""
    rss_gb = _get_process_rss_gb_local()
    alloc_gb = 0.0
    res_gb = 0.0
    try:
        import torch

        if torch.cuda.is_available():
            alloc_gb = float(torch.cuda.memory_allocated(0)) / (1024 ** 3)
            res_gb = float(torch.cuda.memory_reserved(0)) / (1024 ** 3)
    except Exception:
        pass
    print(
        f"[MEM] after_medgemma2_load | CPU RSS: {rss_gb:.2f} GB | "
        f"GPU VRAM: {alloc_gb:.2f} GB (reserved {res_gb:.2f} GB) | "
        f"dtype/quant: {dtype_quant} | vision_chunk: {vision_chunk_size}",
        flush=True,
    )
    return {
        "stage": "after_medgemma2_load",
        "cpu_rss_gb": round(rss_gb, 2),
        "gpu_vram_gb": round(alloc_gb, 2),
        "gpu_vram_reserved_gb": round(res_gb, 2),
        "dtype_quant": dtype_quant,
        "vision_chunk_size": vision_chunk_size,
    }


def select_vision_chunk_size(
    total_vram_gb: Optional[float],
    override: Optional[int] = None,
) -> int:
    """
    Choose lossless vision-tower micro-batch size:
      - `1` when GPU VRAM < 18 GB (15-16 GB T4)
      - `2` when GPU VRAM >= 18 GB (24 GB L4 / RTX 3090/4090 / A100)
    """
    if override is not None:
        return max(1, int(override))
    if total_vram_gb is not None and float(total_vram_gb) < 18.0:
        return 1
    return 2


def _batch_dim0_size(obj: Any) -> Optional[int]:
    shape = getattr(obj, "shape", None)
    if shape is not None and len(shape) >= 1:
        return int(shape[0])
    return None


def _is_batch_sliceable(obj: Any, batch_size: int) -> bool:
    dim0 = _batch_dim0_size(obj)
    if dim0 is not None:
        return dim0 == batch_size
    if isinstance(obj, (list, tuple)) and len(obj) == batch_size:
        return True
    return False


def _slice_batch_item(obj: Any, start: int, end: int) -> Any:
    sliced = obj[start:end]
    return tuple(sliced) if isinstance(obj, tuple) else sliced


def _concat_chunk_outputs(chunks: Sequence[Any]) -> Any:
    """Losslessly concatenate chunked vision encoder outputs along batch dimension 0."""
    if not chunks:
        return None
    if len(chunks) == 1:
        return chunks[0]

    first = chunks[0]
    if first is None:
        return None

    try:
        import torch

        if isinstance(first, torch.Tensor):
            return torch.cat(list(chunks), dim=0)
    except ImportError:
        pass

    if type(first).__module__.startswith("numpy"):
        try:
            import numpy as np

            if isinstance(first, np.ndarray):
                return np.concatenate(list(chunks), axis=0)
        except ImportError:
            pass

    if callable(getattr(type(first), "concat_dim0", None)):
        return type(first).concat_dim0(list(chunks))

    # HF ModelOutput / BaseModelOutputWithPooling or dict
    if isinstance(first, dict) or (hasattr(first, "keys") and hasattr(first, "items")):
        merged = {k: _concat_chunk_outputs([c[k] for c in chunks]) for k in first.keys()}
        return type(first)(**merged)

    if dataclasses.is_dataclass(first):
        merged_dc = {
            f.name: _concat_chunk_outputs([getattr(c, f.name) for c in chunks])
            for f in dataclasses.fields(first)
        }
        return type(first)(**merged_dc)

    if isinstance(first, tuple):
        vals = [_concat_chunk_outputs([c[i] for c in chunks]) for i in range(len(first))]
        if hasattr(first, "_fields"):
            return type(first)(*vals)
        return tuple(vals)

    if isinstance(first, list):
        if _batch_dim0_size(first) is None and first and (
            hasattr(first[0], "shape") or isinstance(first[0], (dict, tuple, list)) or dataclasses.is_dataclass(first[0])
        ):
            return [_concat_chunk_outputs([c[i] for c in chunks]) for i in range(len(first))]
        combined: List[Any] = []
        for c in chunks:
            combined.extend(c)
        return combined

    return first


def install_vision_tower_microbatching(
    model: Any,
    vision_chunk_size: int = 2,
) -> Dict[str, Any]:
    """
    Wrap `vision_tower.forward` (or fallback `vision_model` / `get_image_features`) so
    multi-slice batches (`B > vision_chunk_size`) run in lossless micro-batches of
    `vision_chunk_size` slices, preventing the multi-GiB `sdpa_attention_forward` VRAM spike.
    """
    chunk_size = max(1, int(vision_chunk_size))
    inner_model = getattr(model, "model", None)

    target_obj: Any = None
    target_attr = "forward"
    target_name = ""

    for root_lbl, root in (("model", model), ("model.model", inner_model)):
        if root is None:
            continue
        for attr in ("vision_tower", "vision_model"):
            cand = getattr(root, attr, None)
            if cand is not None and callable(getattr(cand, "forward", None)):
                target_obj = cand
                target_attr = "forward"
                target_name = f"{root_lbl}.{attr}.forward"
                break
        if target_obj is not None:
            break

    if target_obj is None:
        for root_lbl, root in (("model", model), ("model.model", inner_model)):
            if root is not None and callable(getattr(root, "get_image_features", None)):
                target_obj = root
                target_attr = "get_image_features"
                target_name = f"{root_lbl}.get_image_features"
                break

    if target_obj is None:
        return {"installed": False, "target": None, "vision_chunk_size": chunk_size}

    if getattr(target_obj, "_v316_microbatch_wrapped", False):
        return {
            "installed": True,
            "already_wrapped": True,
            "target": target_name,
            "vision_chunk_size": getattr(target_obj, "_v316_vision_chunk_size", chunk_size),
        }

    orig_fn = getattr(target_obj, target_attr)

    @functools.wraps(orig_fn)
    def _microbatched_fn(*args: Any, **kwargs: Any) -> Any:
        pv = kwargs.get("pixel_values")
        if pv is None and args:
            pv = args[0]

        batch_n = _batch_dim0_size(pv)
        if batch_n is None and isinstance(pv, (list, tuple)):
            batch_n = len(pv)

        if batch_n is None or batch_n <= chunk_size:
            return orig_fn(*args, **kwargs)

        slice_arg_flags = [_is_batch_sliceable(a, batch_n) for a in args]
        slice_kw_keys = {
            k
            for k, v in kwargs.items()
            if (k in _BATCH_SLICE_KWARGS or _batch_dim0_size(v) == batch_n)
            and _is_batch_sliceable(v, batch_n)
        }

        chunk_outputs: List[Any] = []
        for start in range(0, batch_n, chunk_size):
            end = min(start + chunk_size, batch_n)
            c_args = tuple(
                _slice_batch_item(a, start, end) if is_s else a
                for a, is_s in zip(args, slice_arg_flags)
            )
            c_kwargs = {
                k: (_slice_batch_item(v, start, end) if k in slice_kw_keys else v)
                for k, v in kwargs.items()
            }
            chunk_outputs.append(orig_fn(*c_args, **c_kwargs))
            if end < batch_n and batch_n >= 8:
                try:
                    import torch

                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                except Exception:
                    pass

        return _concat_chunk_outputs(chunk_outputs)

    setattr(target_obj, target_attr, _microbatched_fn)
    target_obj._v316_microbatch_wrapped = True
    target_obj._v316_vision_chunk_size = chunk_size
    return {"installed": True, "target": target_name, "vision_chunk_size": chunk_size}


def offload_unused_audio_tower(model: Any) -> Dict[str, Any]:
    """Move unused multimodal `audio_tower` submodules to CPU during CT inference to save VRAM."""
    inner_model = getattr(model, "model", None)
    offloaded: List[str] = []
    seen_ids = set()

    for root_lbl, root in (("model", model), ("model.model", inner_model)):
        if root is None:
            continue
        aud = getattr(root, "audio_tower", None)
        if aud is not None and id(aud) not in seen_ids and callable(getattr(aud, "to", None)):
            seen_ids.add(id(aud))
            aud.to("cpu")
            offloaded.append(f"{root_lbl}.audio_tower")

    if offloaded:
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass

    return {"offloaded": bool(offloaded), "modules": offloaded}


class MedGemma2VLM(Base3DCTModel):
    """
    Sequential VRAM-safe `google/medgemma-2-E4B-it` VLM (Gemma 4 architecture).
    Loaded in 4-bit NF4 on 15 GB T4 (`colab_t4`) or BF16 on `hospital_24gb`.
    """

    def __init__(
        self,
        profile: str = "colab_t4",
        model_id: Optional[str] = None,
        local_dir: Optional[str | Path] = None,
        mode: str = "abdomen",  # "brain" or "abdomen"
        enable_thinking: bool = False,
        max_soft_tokens: Optional[int] = None,
        load_in_4bit: Optional[bool] = None,
        vision_chunk_size: Optional[int] = None,
    ) -> None:
        spec = get_compute_profile(profile)
        chosen_id = model_id or spec.medgemma_model_id or DEFAULT_MEDGEMMA2_E4B_MODEL_ID
        super().__init__(model_id=chosen_id, device="cuda")
        self.profile = profile
        self.local_dir = Path(local_dir) if local_dir else None
        self.mode = str(mode or "abdomen").strip().lower()
        self.enable_thinking = bool(enable_thinking)
        self.max_soft_tokens = int(max_soft_tokens or spec.medgemma_max_soft_tokens)
        self.load_in_4bit = spec.medgemma_load_in_4bit if load_in_4bit is None else bool(load_in_4bit)
        self.vision_chunk_size = vision_chunk_size
        self._active_vision_chunk_size: int = max(1, int(vision_chunk_size)) if vision_chunk_size is not None else 2
        self._loaded_dtype_quant: str = "4bit-NF4" if self.load_in_4bit else "bf16"
        self.active_source = chosen_id

    def _resolve_sources(self) -> List[str]:
        candidates: List[str] = []
        if self.local_dir and self.local_dir.is_dir() and any(self.local_dir.iterdir()):
            candidates.append(str(self.local_dir))
        candidates.append(self.model_id)
        return list(dict.fromkeys(candidates))

    @staticmethod
    def build_load_kwargs(
        profile: str,
        is_local: bool,
        cuda_available: bool,
        load_in_4bit: bool,
        supports_use_kernels: bool = False,
        bnb_config: Any = None,
        torch_dtype: Any = None,
        total_vram_gb: Optional[float] = None,
        supports_dtype_kwarg: bool = True,
    ) -> Dict[str, Any]:
        """
        Build direct-to-GPU 4-bit/BF16 model loading kwargs (`low_cpu_mem_usage=True`,
        explicit `fp16`/`bf16` non-quantized weights, and `max_memory` offload on <18 GB T4)
        so weights stream directly to VRAM with maximum vision-token headroom.
        """
        if cuda_available:
            if total_vram_gb is not None and float(total_vram_gb) < 18.0:
                device_map: Any = "auto"
                max_memory: Optional[Dict[Any, str]] = {0: "12GiB", "cpu": "32GiB"}
            else:
                device_map = {"": 0}
                max_memory = None
        else:
            device_map = "auto"
            max_memory = None

        kwargs: Dict[str, Any] = {
            "low_cpu_mem_usage": True,
            "device_map": device_map,
            "local_files_only": is_local,
        }
        if max_memory is not None:
            kwargs["max_memory"] = max_memory
        if supports_use_kernels:
            kwargs["use_kernels"] = False
        if load_in_4bit and bnb_config is not None:
            kwargs["quantization_config"] = bnb_config
        if torch_dtype is not None:
            if supports_dtype_kwarg:
                kwargs["dtype"] = torch_dtype
            else:
                kwargs["torch_dtype"] = torch_dtype
        return kwargs

    def load(self) -> None:
        import torch
        import transformers
        from transformers import AutoProcessor, BitsAndBytesConfig

        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU required to load MedGemma 2 E4B.")

        model_cls = getattr(
            transformers,
            "AutoModelForMultimodalLM",
            getattr(transformers, "AutoModelForImageTextToText", None),
        )
        if model_cls is None:
            raise RuntimeError("transformers>=4.51 is required for MedGemma 2 / Gemma 4 loading.")

        is_t4 = str(self.profile).strip().lower() == "colab_t4"
        compute_dtype = torch.float16 if is_t4 else (
            torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        )
        bnb_cfg = None
        if self.load_in_4bit:
            bnb_cfg = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_use_double_quant=True,
                bnb_4bit_compute_dtype=compute_dtype,
            )
        # Keep non-quantized layers (embeddings, norms, vision tower) in fp16/bf16 instead of fp32
        model_dtype = compute_dtype

        fp_params = inspect.signature(model_cls.from_pretrained).parameters
        has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in fp_params.values())
        supports_use_kernels = "use_kernels" in fp_params
        supports_dtype_kwarg = ("dtype" in fp_params) or has_var_kw
        cuda_ok = bool(torch.cuda.is_available())
        total_vram_gb = float(torch.cuda.get_device_properties(0).total_memory) / (1024 ** 3) if cuda_ok else None

        last_err: Optional[Exception] = None
        for source in self._resolve_sources():
            try:
                is_local = Path(source).is_dir()
                proc_kwargs: Dict[str, Any] = {"local_files_only": is_local}
                if "max_soft_tokens" in inspect.signature(AutoProcessor.from_pretrained).parameters:
                    proc_kwargs["max_soft_tokens"] = self.max_soft_tokens
                self.processor = AutoProcessor.from_pretrained(source, **proc_kwargs)

                load_kwargs = self.build_load_kwargs(
                    profile=self.profile,
                    is_local=is_local,
                    cuda_available=cuda_ok,
                    load_in_4bit=self.load_in_4bit,
                    supports_use_kernels=supports_use_kernels,
                    bnb_config=bnb_cfg,
                    torch_dtype=model_dtype,
                    total_vram_gb=total_vram_gb,
                    supports_dtype_kwarg=supports_dtype_kwarg,
                )
                try:
                    self.model = model_cls.from_pretrained(source, **load_kwargs).eval()
                except TypeError:
                    if "dtype" in load_kwargs:
                        retry_kwargs = dict(load_kwargs)
                        retry_kwargs["torch_dtype"] = retry_kwargs.pop("dtype")
                        self.model = model_cls.from_pretrained(source, **retry_kwargs).eval()
                    else:
                        raise
                offload_unused_audio_tower(self.model)
                eff_chunk = select_vision_chunk_size(total_vram_gb, override=self.vision_chunk_size)
                install_vision_tower_microbatching(self.model, vision_chunk_size=eff_chunk)
                self._active_vision_chunk_size = eff_chunk
                dtype_tag = str(compute_dtype).replace("torch.", "")
                self._loaded_dtype_quant = f"4bit-NF4/{dtype_tag}" if self.load_in_4bit else dtype_tag
                self.active_source = source
                return
            except Exception as exc:
                last_err = exc
                continue
        raise RuntimeError(f"Unable to load MedGemma 2 E4B weights: {last_err}")

    def prepare_rgb_slice_pairs(
        self,
        volume_path_or_array: Any,
        context: Optional[Dict[str, Any]] = None,
    ) -> List[Tuple[Any, str]]:
        """Pre-extract equidistant 3-window RGB PIL slices so 3D volumes can be freed before VLM loading."""
        import gc
        import numpy as np
        from PIL import Image
        from pipeline.visualize import compute_equidistant_z_indices, orient_slice_radiological

        ctx = context or {}
        if isinstance(volume_path_or_array, (str, Path)):
            import nibabel as nib

            vol = np.asarray(nib.load(str(volume_path_or_array)).dataobj, dtype=np.float32)
        else:
            vol = np.asarray(volume_path_or_array, dtype=np.float32)

        nz = int(vol.shape[2])
        max_slices = int(ctx.get("max_slices", 24))
        is_head = self.mode == "brain" or ctx.get("module") == "head_ich"
        is_cap = (self.mode == "cap" or ctx.get("module") == "cap") and not is_head
        is_abdomen = (self.mode == "abdomen" or ctx.get("module") == "abdomen") and not is_head and not is_cap
        if is_cap:
            z_indices = select_prioritized_z_indices(
                nz=nz,
                max_slices=max_slices,
                priority_z_indices=ctx.get("priority_z_indices"),
                organ_z_bounds=ctx.get("liver_z_bounds"),
                secondary_z_bounds=ctx.get("thorax_axilla_z_bounds"),
            )
            rgb_fn = encode_ct_slice_medgemma2_rgb
        elif is_abdomen:
            z_indices = select_prioritized_z_indices(
                nz=nz,
                max_slices=max_slices,
                priority_z_indices=ctx.get("priority_z_indices"),
                organ_z_bounds=ctx.get("liver_z_bounds"),
            )
            rgb_fn = encode_abdomen_ct_slice_medgemma2_rgb
        elif is_head:
            z_indices = compute_equidistant_z_indices(nz=nz, max_slices=max_slices)
            rgb_fn = encode_head_ct_slice_medgemma2_rgb
        else:
            z_indices = compute_equidistant_z_indices(nz=nz, max_slices=max_slices)
            rgb_fn = encode_ct_slice_medgemma2_rgb
        panel_size = int(ctx.get("panel_size", 384))
        pairs: List[Tuple[Any, str]] = []
        for idx, z_idx in enumerate(z_indices, start=1):
            rgb = rgb_fn(orient_slice_radiological(vol[:, :, z_idx], "axial"))
            pil = Image.fromarray(rgb, mode="RGB").resize((panel_size, panel_size), Image.Resampling.BILINEAR)
            pairs.append((pil, f"SLICE {idx} (Z={z_idx})"))
        del vol
        gc.collect()
        return pairs

    def predict_volume(
        self,
        volume_path_or_array: Any,
        clinical_indication: str = "",
        context: Optional[Dict[str, Any]] = None,
        precomputed_slice_pairs: Optional[Sequence[Tuple[Any, str]]] = None,
    ) -> VLMVolumePrediction:
        t0 = time.perf_counter()
        ctx = context or {}
        pairs: List[Tuple[Any, str]]
        if precomputed_slice_pairs is not None:
            pairs = list(precomputed_slice_pairs)
        else:
            if volume_path_or_array is None:
                return VLMVolumePrediction(
                    model_name="MedGemma 2 E4B Volumetric CT VLM",
                    model_id=self.model_id,
                    status="FAILED",
                    error="No 3D volume or precomputed RGB slice pairs provided.",
                    latency_sec=round(time.perf_counter() - t0, 3),
                )
            pairs = self.prepare_rgb_slice_pairs(volume_path_or_array, context=ctx)

        try:
            if self.model is None:
                self.load()
        except Exception as exc:
            return VLMVolumePrediction(
                model_name="MedGemma 2 E4B Volumetric CT VLM",
                model_id=self.model_id,
                status="SKIPPED_WEIGHTS",
                error=f"{type(exc).__name__}: {exc}",
                latency_sec=round(time.perf_counter() - t0, 3),
            )

        import torch

        if self.mode == "brain" or ctx.get("module") == "head_ich":
            prompt = (
                f"Clinical indication: {clinical_indication or 'Non-contrast Head CT ICH triage'}. "
                "Output in English ONLY for radiologist CADt review. Assess intracranial hemorrhage "
                "(parenchymal, subdural, epidural, subarachnoid, intraventricular), midline shift, "
                "mass effect, hydrocephalus, and sulcal effacement. Cite ONLY verified metrics."
            )
        elif self.mode == "cap" or ctx.get("module") == "cap":
            prompt = (
                f"Clinical indication: {clinical_indication or 'Contrast-enhanced CAP CT oncology staging review'}. "
                "Output in English ONLY for consultant radiologist review. "
                "PRIORITY 1 (LOCOREGIONAL): Explicitly inspect superior thoracic slices for breast parenchyma asymmetry, "
                "skin thickening (>3 mm), post-surgical lumpectomy/seroma changes, focal breast or chest-wall masses, "
                "and bilateral axillary, subpectoral, internal mammary, or mediastinal lymphadenopathy (short-axis >=10 mm or rounded). "
                "PRIORITY 2 (DISTANT & PELVIC): Assess lung parenchyma, pleura/effusions, liver, spleen, pancreas, adrenals, "
                "kidneys, peritoneum, pelvic organs (including uterine fibroids/calcifications), and visualized spine/bones "
                "(lytic/sclerotic lesions, spondylolisthesis). "
                "CONTRAST GUARDRAIL: On contrast-enhanced CT, DO NOT call enhancing renal parenchyma/collecting-system contrast "
                "'nephrolithiasis', DO NOT call opacified intrahepatic/pancreatic vessels 'calcifications', and DO NOT call "
                "normal pulmonary vessels 'nodules'. Cite ONLY visually confirmed observations and verified metrics."
            )
        else:
            prompt = (
                f"Clinical indication: {clinical_indication or 'Abdominal CT quantitative review'}. "
                "Output in English ONLY. Assess liver, gallbladder/biliary tree, spleen, pancreas, "
                "kidneys, vasculature, peritoneum, and bones. On contrast-enhanced CT, do not misclassify "
                "enhancing vessels or collecting-system contrast as calculi/calcifications. Cite ONLY verified metrics."
            )

        messages = build_medgemma2_multimodal_messages(
            slice_images_and_labels=pairs,
            prompt_text=prompt,
            max_soft_tokens=self.max_soft_tokens,
            anatomical_context=ctx,
        )
        chat_kwargs: Dict[str, Any] = {"tokenize": True, "add_generation_prompt": True, "return_dict": True, "return_tensors": "pt"}
        if self.enable_thinking:
            chat_kwargs["enable_thinking"] = True
        try:
            inputs = self.processor.apply_chat_template(messages, **chat_kwargs).to(self.model.device)
        except TypeError:
            chat_kwargs.pop("enable_thinking", None)
            inputs = self.processor.apply_chat_template(messages, **chat_kwargs).to(self.model.device)

        input_len = inputs["input_ids"].shape[-1]
        _log_medgemma2_loaded_memory(
            dtype_quant=self._loaded_dtype_quant,
            vision_chunk_size=self._active_vision_chunk_size,
        )
        with torch.inference_mode():
            out_ids = self.model.generate(**inputs, max_new_tokens=1024, do_sample=False)
        raw_decoded = self.processor.decode(out_ids[0][input_len:], skip_special_tokens=True)
        clean_text, thinking_trace = strip_thinking_channel(raw_decoded)
        findings = [ln.strip("-* ").strip() for ln in clean_text.splitlines() if ln.strip()][:12]

        return VLMVolumePrediction(
            model_name="MedGemma 2 E4B Volumetric CT VLM",
            model_id=self.active_source,
            status="COMPLETED",
            findings=findings,
            narrative_report=clean_text,
            thinking_trace=thinking_trace,
            latency_sec=round(time.perf_counter() - t0, 3),
            peak_vram_mb=current_peak_vram_mb(),
        )

    # -------------------------------------------------------------------------
    # OmniRad SI v4.0 Sprint 3: Candidate-Guided Regional Verifier & Sweeps
    # -------------------------------------------------------------------------

    def _generate_text_from_pairs(
        self,
        slice_pairs: Sequence[Tuple[Any, str]],
        prompt_text: str,
        anatomical_context: Optional[Dict[str, Any]] = None,
        max_new_tokens: int = 384,
        generate_fn: Optional[Any] = None,
    ) -> Tuple[str, Optional[str]]:
        if generate_fn is not None:
            raw = generate_fn(list(slice_pairs), prompt_text, anatomical_context)
            return strip_thinking_channel(str(raw or ""))

        import torch

        messages = build_medgemma2_multimodal_messages(
            slice_images_and_labels=slice_pairs,
            prompt_text=prompt_text,
            max_soft_tokens=self.max_soft_tokens,
            anatomical_context=anatomical_context,
        )
        chat_kwargs: Dict[str, Any] = {
            "tokenize": True,
            "add_generation_prompt": True,
            "return_dict": True,
            "return_tensors": "pt",
        }
        if self.enable_thinking:
            chat_kwargs["enable_thinking"] = True
        try:
            inputs = self.processor.apply_chat_template(messages, **chat_kwargs).to(self.model.device)
        except TypeError:
            chat_kwargs.pop("enable_thinking", None)
            inputs = self.processor.apply_chat_template(messages, **chat_kwargs).to(self.model.device)

        input_len = inputs["input_ids"].shape[-1]
        with torch.inference_mode():
            out_ids = self.model.generate(**inputs, max_new_tokens=int(max_new_tokens), do_sample=False)
        raw_decoded = self.processor.decode(out_ids[0][input_len:], skip_special_tokens=True)
        return strip_thinking_channel(raw_decoded)

    def verify_candidate(
        self,
        candidate: CandidateFinding,
        slab_package: Dict[str, Any],
        clinical_indication: str = "",
        anatomical_context: Optional[Dict[str, Any]] = None,
        generate_fn: Optional[Any] = None,
    ) -> CandidateVerificationResult:
        """
        Inspect a candidate-centered multi-window RGB slab and return a strictly parsed
        `CandidateVerificationResult` without ever mutating deterministic `CandidateFinding` metrics.
        """
        t0 = time.perf_counter()
        pairs = list((slab_package or {}).get("rgb_pil_pairs") or [])
        z_indices = [int(z) for z in ((slab_package or {}).get("slice_indices") or [])]
        if not pairs:
            return CandidateVerificationResult(
                finding_id=candidate.finding_id,
                verifier_model_id=self.active_source,
                verifier_status="SKIPPED",
                artifact_subtype=None,
                clinical_description="No RGB slab slices available for visual verification.",
                slice_indices_inspected=tuple(z_indices),
                tokens_per_slice=self.max_soft_tokens,
                latency_sec=round(time.perf_counter() - t0, 4),
            )

        prompt = build_candidate_verifier_prompt(candidate, clinical_indication=clinical_indication)
        clean_text, thinking_trace = self._generate_text_from_pairs(
            slice_pairs=pairs,
            prompt_text=prompt,
            anatomical_context=anatomical_context,
            max_new_tokens=224,
            generate_fn=generate_fn,
        )
        res = parse_candidate_verification_output(
            raw_text=clean_text,
            candidate=candidate,
            verifier_model_id=self.active_source,
            slice_indices_inspected=z_indices,
            tokens_per_slice=self.max_soft_tokens,
            latency_sec=round(time.perf_counter() - t0, 4),
            thinking_trace_hint=thinking_trace,
        )
        if thinking_trace and not res.thinking_trace:
            return CandidateVerificationResult(
                finding_id=res.finding_id,
                verifier_model_id=res.verifier_model_id,
                verifier_status=res.verifier_status,
                artifact_subtype=res.artifact_subtype,
                clinical_description=res.clinical_description,
                slice_indices_inspected=res.slice_indices_inspected,
                tokens_per_slice=res.tokens_per_slice,
                verifier_raw_score=res.verifier_raw_score,
                thinking_trace=thinking_trace,
                latency_sec=res.latency_sec,
                raw_output_preview=res.raw_output_preview,
            )
        return res

    def run_regional_verification_passes(
        self,
        regional_packages: Dict[str, Dict[str, Any]],
        unable_to_assess: Sequence[Any] = (),
        clinical_indication: str = "",
        anatomical_context: Optional[Dict[str, Any]] = None,
        generate_fn: Optional[Any] = None,
        memory_release_cb: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """
        Execute sequential region-by-region VLM verification (`thorax_breast_axilla`, `abdomen`,
        `pelvis_bones`) within `config/vlm_ceilings.json` limits, calling memory release after
        every regional pass and tagging unsegmented-anatomy fallback sweeps explicitly.
        """
        ceiling_spec = load_vlm_ceiling_spec(profile=self.profile, tokens_per_slice=self.max_soft_tokens)
        max_pass_slices = int(ceiling_spec.get("max_slices_per_pass", 32))

        uta_dicts: List[Dict[str, Any]] = []
        for u in unable_to_assess or ():
            if hasattr(u, "to_dict"):
                uta_dicts.append(u.to_dict())
            elif isinstance(u, dict):
                uta_dicts.append(dict(u))

        if generate_fn is None and self.model is None:
            try:
                self.load()
            except Exception as exc:
                skipped: List[Dict[str, Any]] = []
                skipped_by_id: Dict[str, Dict[str, Any]] = {}
                for reg_name, pkg in (regional_packages or {}).items():
                    for cand in list(pkg.get("selected_candidates") or []) + list(pkg.get("deferred_candidates") or []):
                        item = CandidateVerificationResult(
                            finding_id=cand.finding_id,
                            verifier_model_id=self.model_id,
                            verifier_status="SKIPPED",
                            artifact_subtype=None,
                            clinical_description=f"VLM verifier unavailable ({type(exc).__name__}); deterministic metrics preserved.",
                            slice_indices_inspected=(),
                            tokens_per_slice=self.max_soft_tokens,
                        ).to_dict()
                        skipped.append(item)
                        skipped_by_id[cand.finding_id] = item
                return {
                    "status": "SKIPPED_WEIGHTS",
                    "error": f"{type(exc).__name__}: {exc}",
                    "profile": self.profile,
                    "tokens_per_slice": self.max_soft_tokens,
                    "ceiling_spec": ceiling_spec,
                    "verifications": skipped,
                    "verifications_by_id": skipped_by_id,
                    "regional_fallback_reviews": [],
                    "region_summaries": {},
                    "synthesized_regional_narrative": "",
                    "peak_vram_mb": current_peak_vram_mb(),
                }

        all_verifications: List[Dict[str, Any]] = []
        verifications_by_id: Dict[str, Dict[str, Any]] = {}
        fallback_reviews: List[Dict[str, Any]] = []
        region_summaries: Dict[str, Dict[str, Any]] = {}
        narrative_sections: List[str] = []

        for reg_name, pkg in (regional_packages or {}).items():
            reg_key = str(reg_name).strip().lower()
            selected_cands = list(pkg.get("selected_candidates") or [])
            deferred_cands = list(pkg.get("deferred_candidates") or [])
            cand_slabs = dict(pkg.get("candidate_slabs") or {})
            reg_ctx_pkg = dict(pkg.get("regional_context") or {})
            pass_budget = int(pkg.get("max_slices_per_pass") or max_pass_slices)
            slices_used = 0
            max_single_pass_slices = 0
            reg_verified = 0
            reg_artifact = 0
            reg_indet = 0
            reg_skipped = 0

            for cand in selected_cands:
                slab = dict(cand_slabs.get(cand.finding_id) or {})
                slab_pairs = list(slab.get("rgb_pil_pairs") or [])
                if len(slab_pairs) > pass_budget:
                    slab = {
                        **slab,
                        "rgb_pil_pairs": slab_pairs[:pass_budget],
                        "slice_indices": list(slab.get("slice_indices") or [])[:pass_budget],
                    }
                    slab_pairs = list(slab["rgb_pil_pairs"])
                reg_anat_ctx = dict(anatomical_context or {})
                reg_anat_ctx["active_region"] = reg_key
                ver_obj = self.verify_candidate(
                    candidate=cand,
                    slab_package=slab,
                    clinical_indication=clinical_indication,
                    anatomical_context=reg_anat_ctx,
                    generate_fn=generate_fn,
                )
                pass_n = len(slab_pairs)
                slices_used += pass_n
                if pass_n > max_single_pass_slices:
                    max_single_pass_slices = pass_n
                if ver_obj.verifier_status == "VERIFIED_FINDING":
                    reg_verified += 1
                elif ver_obj.verifier_status == "LIKELY_ARTIFACT":
                    reg_artifact += 1
                elif ver_obj.verifier_status == "INDETERMINATE":
                    reg_indet += 1
                else:
                    reg_skipped += 1

                vd = ver_obj.to_dict()
                all_verifications.append(vd)
                verifications_by_id[cand.finding_id] = vd

            for cand in deferred_cands:
                vd = CandidateVerificationResult(
                    finding_id=cand.finding_id,
                    verifier_model_id=self.active_source,
                    verifier_status="SKIPPED",
                    artifact_subtype=None,
                    clinical_description=(
                        "Deferred beyond per-region VLM candidate cap; deterministic detector metrics preserved."
                    ),
                    slice_indices_inspected=(),
                    tokens_per_slice=self.max_soft_tokens,
                ).to_dict()
                all_verifications.append(vd)
                verifications_by_id[cand.finding_id] = vd
                reg_skipped += 1

            # Trigger lightweight regional fallback review for unsegmented anatomy or zero-candidate regions
            reg_uta = [
                u for u in uta_dicts
                if str(u.get("region") or "").strip().lower() == reg_key
            ]
            ctx_pairs = list(reg_ctx_pkg.get("rgb_pil_pairs") or [])
            ctx_zs = [int(z) for z in (reg_ctx_pkg.get("slice_indices") or [])]
            fallback_triggered = bool(reg_uta or len(selected_cands) == 0)
            fallback_summary: Optional[str] = None
            if fallback_triggered and ctx_pairs:
                # Independent sequential forward pass: bound strictly by `pass_budget`, never starved by prior calls
                use_pairs = ctx_pairs[:pass_budget]
                use_zs = ctx_zs[:pass_budget]
                if len(use_pairs) > max_single_pass_slices:
                    max_single_pass_slices = len(use_pairs)
                reason_codes = [str(u.get("reason_code") or "UNKNOWN") for u in reg_uta]
                fb_prompt = (
                    f"REGIONAL FALLBACK REVIEW — Region: {reg_key}. "
                    f"Clinical indication: {clinical_indication or 'CT clinical review'}. "
                    f"Triggered by: {', '.join(reason_codes) if reason_codes else 'no_detector_candidates'}. "
                    "Output strictly in English. Inspect these regional multi-window RGB slices for gross "
                    "visual abnormalities in unsegmented structures (e.g., axillae, chest wall, lymph nodes, "
                    "soft tissue, or bones). Do NOT invent quantitative measurements or claim detector confirmation."
                )
                fb_ctx = dict(anatomical_context or {})
                fb_ctx["active_region"] = reg_key
                fb_ctx["review_mode"] = "REGIONAL_FALLBACK_UNSEGMENTED_REVIEW"
                fb_clean, _ = self._generate_text_from_pairs(
                    slice_pairs=use_pairs,
                    prompt_text=fb_prompt,
                    anatomical_context=fb_ctx,
                    max_new_tokens=320,
                    generate_fn=generate_fn,
                )
                fallback_summary = fb_clean or "No gross additional abnormality noted on regional fallback sweep."
                fallback_reviews.append(
                    {
                        "region": reg_key,
                        "review_mode": "REGIONAL_FALLBACK_UNSEGMENTED_REVIEW",
                        "detector_confirmed": False,
                        "slice_indices_inspected": use_zs,
                        "triggered_by_unable_reasons": reason_codes,
                        "summary_text": fallback_summary,
                    }
                )
                # Keep unverified regional fallback reviews strictly out of `synthesized_regional_narrative`
                # so they route exclusively to the Quarantined Unverified VLM Notes box (no leakage/duplication).

            region_summaries[reg_key] = {
                "selected_count": len(selected_cands),
                "deferred_count": len(deferred_cands),
                "verified_count": reg_verified,
                "likely_artifact_count": reg_artifact,
                "indeterminate_count": reg_indet,
                "skipped_count": reg_skipped,
                "slices_used": slices_used,
                "max_single_pass_slices": max_single_pass_slices,
                "pass_slice_ceiling": pass_budget,
                "fallback_review_executed": bool(fallback_summary is not None),
            }
            if reg_verified:
                region_lines = []
                for c in selected_cands:
                    v = verifications_by_id.get(c.finding_id) or {}
                    if str(v.get("verifier_status") or "").upper() != "VERIFIED_FINDING":
                        continue
                    region_lines.append(
                        f"- [#{c.finding_id}] {v.get('clinical_description', '')}"
                    )
                if region_lines:
                    narrative_sections.append(f"[{reg_key.upper()} — Verified Candidates]\n" + "\n".join(region_lines))

            release_cuda_memory()
            if memory_release_cb is not None:
                memory_release_cb(f"after_vlm_region_{reg_key}")

        return {
            "status": "COMPLETED",
            "profile": self.profile,
            "tokens_per_slice": self.max_soft_tokens,
            "ceiling_spec": ceiling_spec,
            "verifications": all_verifications,
            "verifications_by_id": verifications_by_id,
            "regional_fallback_reviews": fallback_reviews,
            "region_summaries": region_summaries,
            "synthesized_regional_narrative": "\n\n".join(narrative_sections),
            "peak_vram_mb": current_peak_vram_mb(),
        }


DEFAULT_VLM_CEILINGS_PATH = Path(__file__).resolve().parents[2] / "config" / "vlm_ceilings.json"

_BUILTIN_VLM_CEILINGS: Dict[str, Dict[str, Dict[str, Any]]] = {
    "colab_t4": {
        "70": {
            "max_slices_per_pass": 12,
            "max_candidates_per_region": 8,
            "slab_slices_per_candidate": 5,
            "regional_context_slices": 8,
            "safe_headroom_ratio": 0.88,
        },
        "140": {
            "max_slices_per_pass": 6,
            "max_candidates_per_region": 6,
            "slab_slices_per_candidate": 3,
            "regional_context_slices": 4,
            "safe_headroom_ratio": 0.88,
        },
    },
    "hospital_24gb": {
        "70": {
            "max_slices_per_pass": 96,
            "max_candidates_per_region": 16,
            "slab_slices_per_candidate": 5,
            "regional_context_slices": 16,
            "safe_headroom_ratio": 0.88,
        },
        "140": {
            "max_slices_per_pass": 48,
            "max_candidates_per_region": 16,
            "slab_slices_per_candidate": 5,
            "regional_context_slices": 12,
            "safe_headroom_ratio": 0.88,
        },
    },
}

VALID_ARTIFACT_SUBTYPES = frozenset(
    {
        "pulmonary_vessel",
        "excreted_renal_contrast",
        "partial_volume",
        "fibroglandular_parenchyma",
        "vascular_enhancement",
        "pelvic_bladder_overlap",
        "beam_hardening_or_motion",
        "calcified_granuloma_or_benign_focus",
        "verifier_negation_override",
        "other_artifact",
    }
)


def load_vlm_ceiling_spec(
    profile: str = "colab_t4",
    tokens_per_slice: int = 70,
    ceilings_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Load profile- and soft-token-budget-specific VLM slice/candidate ceilings from `config/vlm_ceilings.json`."""
    prof_key = str(profile or "colab_t4").strip().lower()
    if prof_key not in _BUILTIN_VLM_CEILINGS:
        prof_key = "colab_t4"
    tok_key = "140" if int(tokens_per_slice) > 70 else "70"

    cpath = Path(ceilings_path) if ceilings_path is not None else DEFAULT_VLM_CEILINGS_PATH
    raw_data: Optional[Dict[str, Any]] = None
    if cpath.is_file():
        try:
            loaded = json.loads(cpath.read_text(encoding="utf-8"))
            if isinstance(loaded, dict):
                raw_data = loaded
        except (OSError, json.JSONDecodeError):
            raw_data = None

    spec: Dict[str, Any]
    prof_meta: Dict[str, Any] = {}
    if raw_data is not None:
        profs = raw_data.get("profiles") or {}
        prof_meta = profs.get(prof_key) or {}
        soft_map = prof_meta.get("soft_tokens") or {}
        entry = soft_map.get(tok_key)
        spec = dict(entry) if isinstance(entry, dict) else dict(_BUILTIN_VLM_CEILINGS[prof_key][tok_key])
    else:
        spec = dict(_BUILTIN_VLM_CEILINGS[prof_key][tok_key])

    spec["profile"] = prof_key
    spec["tokens_per_slice"] = int(tok_key)
    spec["vram_budget_gb"] = float(prof_meta.get("vram_budget_gb", 15.0 if prof_key == "colab_t4" else 24.0))
    spec["vision_chunk_size"] = int(prof_meta.get("vision_chunk_size", 1 if prof_key == "colab_t4" else 2))
    spec["calibration_source"] = str((raw_data or {}).get("calibration_source", "builtin_conservative_defaults"))
    return spec


def build_candidate_verifier_prompt(candidate: CandidateFinding, clinical_indication: str = "") -> str:
    """Build a strict compact raw-JSON verification prompt anchored to immutable Python metrics."""
    diam_str = f"{candidate.max_3d_diameter_mm:.1f} mm" if candidate.max_3d_diameter_mm is not None else "N/A"
    vol_str = f"{candidate.volume_cc:.2f} cc" if candidate.volume_cc is not None else "N/A"
    hu_str = f"{candidate.mean_hu:.1f} HU" if candidate.mean_hu is not None else "N/A"
    return (
        f"Verify ONE 3D CT candidate. Do NOT invent measurements.\n"
        f"Indication: {clinical_indication or 'CT review'}.\n"
        f"Candidate ID: {candidate.finding_id} | Region: {candidate.region} | Type: {candidate.finding_type} | "
        f"Location: {candidate.anatomical_location} | Detector: {candidate.source_detector}.\n"
        f"IMMUTABLE_METRICS: diameter={diam_str}, volume={vol_str}, mean_hu={hu_str}.\n"
        "Output ONLY a single compact raw JSON object. NO markdown fences, NO prose before or after JSON. "
        "Keep clinical_description under 35 words.\n"
        "CRITICAL POLARITY RULE: If the candidate is NOT clearly visible, if the anatomy appears normal or "
        "unremarkable, or if the region represents normal breast parenchyma / fibroglandular tissue / bone / vessel, "
        'you MUST set "verifier_status" to "LIKELY_ARTIFACT" (never "VERIFIED_FINDING").\n'
        '{"verifier_status": "VERIFIED_FINDING" | "LIKELY_ARTIFACT" | "INDETERMINATE", '
        '"artifact_subtype": null | "pulmonary_vessel" | "excreted_renal_contrast" | "partial_volume" | '
        '"fibroglandular_parenchyma" | "vascular_enhancement" | "pelvic_bladder_overlap" | '
        '"beam_hardening_or_motion", '
        '"confidence": 0.0, '
        '"clinical_description": "concise English phrasing, max 35 words"}'
    )


def _safe_eval_dict_blob(blob: str) -> Optional[Dict[str, Any]]:
    """Parse a JSON or single-quoted Pythonic dict blob with trailing-comma tolerance."""
    if not blob:
        return None
    normalized = re.sub(r",\s*([}\]])", r"\1", blob.strip())
    try:
        parsed = json.loads(normalized)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        pass
    # Safe literal_eval fallback for single-quoted pseudo-JSON (converting bare null/true/false outside quotes)
    try:
        py_blob = re.sub(
            r'("(?:\\.|[^"\\])*"|\'(?:\\.|[^\'\\])*\')|\b(null|true|false)\b',
            lambda m: m.group(1) if m.group(1) is not None else {"null": "None", "true": "True", "false": "False"}[m.group(2).lower()],
            normalized,
            flags=re.IGNORECASE,
        )
        parsed_py = ast.literal_eval(py_blob)
        if isinstance(parsed_py, dict):
            return parsed_py
    except (ValueError, SyntaxError):
        pass
    return None


def _extract_first_json_object(text: str) -> Optional[Dict[str, Any]]:
    """Extract the first valid JSON/dict object from raw VLM text (tolerating fenced blocks & trailing commas)."""
    if not text:
        return None
    cleaned = re.sub(r"```(?:json)?", "", text, flags=re.IGNORECASE).replace("```", "").strip()
    direct = _safe_eval_dict_blob(cleaned)
    if direct is not None:
        return direct

    start = cleaned.find("{")
    while start != -1:
        depth = 0
        in_quote: Optional[str] = None
        escaped = False
        for idx in range(start, len(cleaned)):
            ch = cleaned[idx]
            if escaped:
                escaped = False
                continue
            if ch == "\\" and in_quote is not None:
                escaped = True
                continue
            if ch in ('"', "'"):
                if in_quote is None:
                    in_quote = ch
                elif in_quote == ch:
                    in_quote = None
                continue
            if in_quote is not None:
                continue
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    blob = cleaned[start : idx + 1]
                    parsed = _safe_eval_dict_blob(blob)
                    if parsed is not None:
                        return parsed
                    break
        start = cleaned.find("{", start + 1)
    return None


def _extract_json_or_kv_fallback(text: str) -> Optional[Dict[str, Any]]:
    """
    Hardened parser attempting:
      1. Standard / fenced / trailing-comma / single-quoted / balanced-brace dict extraction.
      2. Truncated-JSON closing repair (missing closing quote/brace from token cap).
      3. Key-value regex extraction for `verifier_status`/`verdict`, `artifact_subtype`,
         `confidence`/`verifier_raw_score`, and `clinical_description`.
    """
    parsed = _extract_first_json_object(text)
    if parsed is not None:
        return parsed

    cleaned = re.sub(r"```(?:json)?", "", str(text or ""), flags=re.IGNORECASE).replace("```", "").strip()
    # 2. Truncated JSON repair (e.g., cut off mid-sentence at 224 tokens)
    if "{" in cleaned:
        frag = cleaned[cleaned.find("{") :].rstrip("\\, \n\t:")
        for suffix in ('"}', "'}", '"} }', "}", "null}", '""}'):
            cand_obj = _safe_eval_dict_blob(frag + suffix)
            if isinstance(cand_obj, dict) and (
                "verifier_status" in cand_obj or "verdict" in cand_obj
            ):
                return cand_obj

    # 3. Structured key-value regex fallback (single or double quotes, null or None)
    out: Dict[str, Any] = {}
    m_stat = re.search(
        r"""['"]?(?:verifier_status|verdict)['"]?\s*[:=]\s*['"]?(VERIFIED_FINDING|LIKELY_ARTIFACT|INDETERMINATE|VERIFIED|ARTIFACT)['"]?""",
        cleaned,
        flags=re.IGNORECASE,
    )
    if m_stat:
        out["verifier_status"] = m_stat.group(1).upper()
        m_art = re.search(
            r"""['"]?(?:artifact_subtype|artifact_reason)['"]?\s*[:=]\s*(null|none|['"]?[a-zA-Z0-9_\- ]+['"]?)""",
            cleaned,
            flags=re.IGNORECASE,
        )
        if m_art:
            raw_a = m_art.group(1).strip().strip("'\"")
            out["artifact_subtype"] = None if raw_a.lower() in {"null", "none"} else raw_a
        m_conf = re.search(
            r"""['"]?(?:confidence|verifier_raw_score|score)['"]?\s*[:=]\s*(-?\d+(?:\.\d+)?)""",
            cleaned,
            flags=re.IGNORECASE,
        )
        if m_conf:
            try:
                out["confidence"] = float(m_conf.group(1))
            except ValueError:
                pass
        m_desc = re.search(
            r"""['"]?(?:clinical_description|description)['"]?\s*[:=]\s*(['"])(.*?)(?:\1|\Z)""",
            cleaned,
            flags=re.IGNORECASE | re.DOTALL,
        )
        if m_desc and m_desc.group(2).strip():
            out["clinical_description"] = m_desc.group(2).strip().rstrip("}")
        return out
    return None


_NORMAL_BREAST_TISSUE_PHRASES = (
    "consistent with breast tissue",
    "normal breast tissue",
    "normal breast parenchyma",
    "normal fibroglandular",
    "benign fibroglandular",
    "fibroglandular breast tissue",
    "fibroglandular parenchyma",
)

_POSITIVE_LESION_CONTRAST_PHRASES = (
    "distinct from",
    "suspicious mass",
    "spiculated mass",
    "discrete mass",
    "focal mass",
)

_VERIFIER_NEGATION_PHRASES = (
    "no sclerotic",
    "no lytic",
    "no focal",
    "no discrete",
    "no lesion",
    "no mass",
    "no nodule",
    "no consolidation",
    "no cyst",
    "no calcification",
    "no calculus",
    "no abnormality",
    "not identified",
    "none identified",
    "is not seen",
    "are not seen",
)

_VERIFIER_UNREMARKABLE_PHRASES = (
    "appear unremarkable",
    "appears unremarkable",
    "is unremarkable",
    "are unremarkable",
    "within normal limits",
    "consistent with normal",
    "normal pelvic bones",
    "normal bone",
    "normal lung",
)

_POSITIVE_CLAUSE_AFFIRM_RE = re.compile(
    r"\b(?:discrete|focal|spiculated|verified|confirmed|hypodense\s+mass|solid\s+nodule|"
    r"pulmonary\s+nodule|hepatic\s+mass|enhancing\s+lesion|suspicious\s+mass|cyst|calcification|calculus)\b",
    re.IGNORECASE,
)


def enforce_verifier_polarity_consistency(
    verdict: str,
    artifact_subtype: Optional[str],
    clinical_description: str,
    candidate: Optional[CandidateFinding] = None,
) -> Tuple[str, Optional[str]]:
    """
    Deterministic polarity consistency guard overriding contradictory `VERIFIED_FINDING`
    verdicts to `LIKELY_ARTIFACT` when the verifier's own description states the region
    is normal, unremarkable, normal breast parenchyma, or explicitly absent.
    """
    if str(verdict or "").upper() != "VERIFIED_FINDING":
        return verdict, artifact_subtype

    desc = str(clinical_description or "").strip().lower()
    if not desc:
        return verdict, artifact_subtype

    # Case A: Normal breast / fibroglandular tissue described as VERIFIED_FINDING
    if any(p in desc for p in _NORMAL_BREAST_TISSUE_PHRASES) and not any(
        p in desc for p in _POSITIVE_LESION_CONTRAST_PHRASES
    ):
        return "LIKELY_ARTIFACT", "fibroglandular_parenchyma"

    # Case B: Negation or unremarkable anatomy without any positive non-negated lesion clause
    clauses = [c.strip() for c in re.split(r"[.;]+", desc) if c.strip()]
    has_neg_or_normal = any(
        any(p in cl for p in _VERIFIER_NEGATION_PHRASES)
        or any(p in cl for p in _VERIFIER_UNREMARKABLE_PHRASES)
        for cl in clauses
    )
    if not has_neg_or_normal:
        return verdict, artifact_subtype

    has_positive_clause = False
    for cl in clauses:
        cl_is_neg = any(p in cl for p in _VERIFIER_NEGATION_PHRASES) or any(
            p in cl for p in _VERIFIER_UNREMARKABLE_PHRASES
        )
        if cl_is_neg:
            continue
        if re.search(r"\b(?:no|not|without|negative for|absence of)\b", cl):
            continue
        if _POSITIVE_CLAUSE_AFFIRM_RE.search(cl):
            has_positive_clause = True
            break

    if not has_positive_clause:
        subtype = (
            "fibroglandular_parenchyma"
            if ("breast" in desc or "fibroglandular" in desc)
            else "verifier_negation_override"
        )
        return "LIKELY_ARTIFACT", subtype

    return verdict, artifact_subtype


def parse_candidate_verification_output(
    raw_text: str,
    candidate: CandidateFinding,
    verifier_model_id: str,
    slice_indices_inspected: Sequence[int],
    tokens_per_slice: int,
    latency_sec: float = 0.0,
    thinking_trace_hint: Optional[str] = None,
) -> CandidateVerificationResult:
    """
    Strictly parse MedGemma 2 candidate-verifier JSON into `CandidateVerificationResult`.
    - Malformed or unrecognized verdicts default safely to `INDETERMINATE` and capture a
      truncated `raw_output_preview` (first 300 chars) for live diagnostics.
    - Any hallucinated numeric measurement fields returned by the VLM are discarded;
      `CandidateFinding` remains immutable.
    """
    cleaned, thinking_trace = strip_thinking_channel(str(raw_text or ""))
    eff_trace = thinking_trace or thinking_trace_hint
    payload = _extract_json_or_kv_fallback(cleaned)

    def _build_preview() -> str:
        if cleaned:
            return cleaned[:300]
        if eff_trace:
            return f"[TRUNCATED_IN_THOUGHT] {eff_trace}"[:300]
        return str(raw_text or "")[:300]

    if payload is None:
        return CandidateVerificationResult(
            finding_id=candidate.finding_id,
            verifier_model_id=str(verifier_model_id),
            verifier_status="INDETERMINATE",
            artifact_subtype=None,
            clinical_description=(
                "Malformed verifier output; deterministic detector metrics preserved for radiologist review."
            ),
            slice_indices_inspected=tuple(int(z) for z in slice_indices_inspected),
            tokens_per_slice=int(tokens_per_slice),
            verifier_raw_score=None,
            thinking_trace=eff_trace,
            latency_sec=float(latency_sec),
            raw_output_preview=_build_preview(),
        )

    raw_verdict = str(payload.get("verdict") or payload.get("verifier_status") or "").strip().upper()
    unrecognized_verdict = False
    if raw_verdict in {"VERIFIED_FINDING", "VERIFIED", "CONFIRMED_VISUAL", "TRUE_FINDING"}:
        verdict = "VERIFIED_FINDING"
    elif raw_verdict in {"LIKELY_ARTIFACT", "ARTIFACT", "FALSE_POSITIVE"}:
        verdict = "LIKELY_ARTIFACT"
    elif raw_verdict == "INDETERMINATE":
        verdict = "INDETERMINATE"
    else:
        verdict = "INDETERMINATE"
        unrecognized_verdict = True

    artifact_subtype: Optional[str] = None
    if verdict == "LIKELY_ARTIFACT":
        raw_art = str(payload.get("artifact_subtype") or payload.get("artifact_reason") or "").strip().lower()
        raw_art = raw_art.replace(" ", "_").replace("-", "_")
        if raw_art in VALID_ARTIFACT_SUBTYPES:
            artifact_subtype = raw_art
        elif "vessel" in raw_art and "lung" in raw_art or "pulmonary_vessel" in raw_art:
            artifact_subtype = "pulmonary_vessel"
        elif "renal" in raw_art and "contrast" in raw_art:
            artifact_subtype = "excreted_renal_contrast"
        elif "partial" in raw_art:
            artifact_subtype = "partial_volume"
        elif "fibroglandular" in raw_art or "breast" in raw_art:
            artifact_subtype = "fibroglandular_parenchyma"
        elif "bladder" in raw_art:
            artifact_subtype = "pelvic_bladder_overlap"
        elif "vascular" in raw_art or "enhancing" in raw_art:
            artifact_subtype = "vascular_enhancement"
        elif "motion" in raw_art or "beam" in raw_art or "streak" in raw_art:
            artifact_subtype = "beam_hardening_or_motion"
        else:
            artifact_subtype = "other_artifact"

    desc = str(payload.get("clinical_description") or payload.get("description") or "").strip()
    desc = desc.replace("**", "").strip()
    if not desc:
        desc = f"{verdict.replace('_', ' ').title()} for {candidate.finding_type} in {candidate.anatomical_location}."

    verdict, artifact_subtype = enforce_verifier_polarity_consistency(
        verdict=verdict,
        artifact_subtype=artifact_subtype,
        clinical_description=desc,
        candidate=candidate,
    )

    raw_score_val: Optional[float] = None
    for sk in ("verifier_raw_score", "confidence", "score"):
        if payload.get(sk) is not None:
            try:
                sf = float(payload[sk])
                raw_score_val = max(0.0, min(1.0, sf))
                break
            except (TypeError, ValueError):
                raw_score_val = None

    return CandidateVerificationResult(
        finding_id=candidate.finding_id,
        verifier_model_id=str(verifier_model_id),
        verifier_status=verdict,  # type: ignore[arg-type]
        artifact_subtype=artifact_subtype,
        clinical_description=desc,
        slice_indices_inspected=tuple(int(z) for z in slice_indices_inspected),
        tokens_per_slice=int(tokens_per_slice),
        verifier_raw_score=raw_score_val,
        thinking_trace=eff_trace,
        latency_sec=float(latency_sec),
        raw_output_preview=_build_preview() if unrecognized_verdict else None,
    )
