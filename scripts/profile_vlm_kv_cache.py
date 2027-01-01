"""
KV-Cache & Vision-Tower VRAM Profiler for MedGemma 2 E4B (`scripts/profile_vlm_kv_cache.py`, v4.0 Sprint 3).

Sweeps slice counts (`24, 48, 64, 96, 128, 150, 192, 240`) across soft visual token budgets
(`70` and `140` tokens/slice) on either a live CUDA GPU or deterministic `--dry-run` analytic
mode (zero GPU/torch/numpy required for offline CI verification).

Outputs a structured JSON benchmark table and optionally updates `config/vlm_ceilings.json`
with measured safe `max_slices_per_pass` ceilings (`peak_reserved_mb <= 0.88 * total_vram_mb`).
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

DEFAULT_SLICE_COUNTS = (24, 48, 64, 96, 128, 150, 192, 240)
DEFAULT_SOFT_TOKENS = (70, 140)
DEFAULT_CEILINGS_PATH = PROJECT_ROOT / "config" / "vlm_ceilings.json"


def _parse_int_list(raw: str, fallback: Sequence[int]) -> List[int]:
    if not raw or not raw.strip():
        return [int(x) for x in fallback]
    return [int(p.strip()) for p in raw.split(",") if p.strip()]


def _make_synthetic_rgb_pairs(n_slices: int, panel_size: int = 384) -> List[Any]:
    from PIL import Image

    return [
        (Image.new("RGB", (panel_size, panel_size), color=((i * 17) % 256, 90, 130)), f"SYNTH {i + 1}")
        for i in range(int(n_slices))
    ]


def _estimate_dry_run_row(
    profile: str,
    n_slices: int,
    tokens_per_slice: int,
    max_new_tokens: int,
    simulate_vram_gb: float,
    safe_headroom_ratio: float,
) -> Dict[str, Any]:
    """
    Analytic Gemma 4 E4B VRAM estimator for CPU `--dry-run` CI verification:
      - Base weights: ~4950 MB (4-bit NF4 on `colab_t4`), ~8900 MB (BF16 on `hospital_24gb`)
      - Vision micro-batch transient buffer: ~420 MB (chunk=1), ~840 MB (chunk=2)
      - KV-cache + multimodal prompt/prefill activations scaling with `(n_slices * tokens_per_slice)`
    """
    is_t4 = str(profile).strip().lower() == "colab_t4"
    base_weights_mb = 4950.0 if is_t4 else 8900.0
    vision_buf_mb = 420.0 if is_t4 else 840.0
    total_tokens = int(n_slices) * int(tokens_per_slice) + int(max_new_tokens) + 128

    # Conservative KV-cache + attention workspace per token (MB) reflecting Gemma 4 E4B layers
    kv_per_tok_mb = 0.24 if is_t4 else 0.34
    prefill_ws_mb = 0.14 * float(n_slices) * float(tokens_per_slice) / 10.0 * 2.5
    allocated_mb = base_weights_mb + vision_buf_mb + kv_per_tok_mb * total_tokens + prefill_ws_mb
    reserved_mb = allocated_mb * 1.12
    total_vram_mb = float(simulate_vram_gb) * 1024.0
    safe_limit_mb = total_vram_mb * float(safe_headroom_ratio)

    if reserved_mb > total_vram_mb:
        return {
            "profile": profile,
            "tokens_per_slice": int(tokens_per_slice),
            "slice_count": int(n_slices),
            "total_visual_tokens": int(n_slices) * int(tokens_per_slice),
            "status": "OOM_CAUGHT",
            "mode": "dry_run_analytic",
            "load_vram_mb": round(base_weights_mb, 1),
            "peak_allocated_mb": round(allocated_mb, 1),
            "peak_reserved_mb": round(reserved_mb, 1),
            "total_vram_mb": round(total_vram_mb, 1),
            "safe_within_headroom": False,
            "prefill_latency_sec": None,
            "decode_latency_sec": None,
            "tokens_per_sec": None,
        }

    prefill_sec = round(0.18 + 0.00045 * total_tokens, 3)
    decode_sec = round(max(0.1, float(max_new_tokens) / (28.0 if is_t4 else 52.0)), 3)
    return {
        "profile": profile,
        "tokens_per_slice": int(tokens_per_slice),
        "slice_count": int(n_slices),
        "total_visual_tokens": int(n_slices) * int(tokens_per_slice),
        "status": "OK",
        "mode": "dry_run_analytic",
        "load_vram_mb": round(base_weights_mb, 1),
        "peak_allocated_mb": round(allocated_mb, 1),
        "peak_reserved_mb": round(reserved_mb, 1),
        "total_vram_mb": round(total_vram_mb, 1),
        "safe_within_headroom": bool(reserved_mb <= safe_limit_mb),
        "prefill_latency_sec": prefill_sec,
        "decode_latency_sec": decode_sec,
        "tokens_per_sec": round(float(max_new_tokens) / decode_sec, 2),
    }


def _run_live_gpu_tier(
    profile: str,
    tokens_per_slice: int,
    slice_counts: Sequence[int],
    max_new_tokens: int,
    model_id: Optional[str],
    safe_headroom_ratio: float,
) -> List[Dict[str, Any]]:
    import torch
    from pipeline.vlm.medgemma2_vlm import MedGemma2VLM, build_medgemma2_multimodal_messages

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU not available; pass --dry-run to execute analytic CPU profiling.")

    total_vram_mb = float(torch.cuda.get_device_properties(0).total_memory) / (1024 ** 2)
    safe_limit_mb = total_vram_mb * float(safe_headroom_ratio)
    rows: List[Dict[str, Any]] = []
    vlm = MedGemma2VLM(
        profile=profile,
        model_id=model_id,
        mode="cap",
        max_soft_tokens=int(tokens_per_slice),
    )
    oom_hit = False
    try:
        vlm.load()
        load_vram_mb = float(torch.cuda.memory_allocated()) / (1024 ** 2)
        for n_slices in slice_counts:
            if oom_hit:
                rows.append(
                    {
                        "profile": profile,
                        "tokens_per_slice": int(tokens_per_slice),
                        "slice_count": int(n_slices),
                        "total_visual_tokens": int(n_slices) * int(tokens_per_slice),
                        "status": "SKIPPED_AFTER_OOM",
                        "mode": "live_gpu",
                        "load_vram_mb": round(load_vram_mb, 1),
                        "peak_allocated_mb": None,
                        "peak_reserved_mb": None,
                        "total_vram_mb": round(total_vram_mb, 1),
                        "safe_within_headroom": False,
                        "prefill_latency_sec": None,
                        "decode_latency_sec": None,
                        "tokens_per_sec": None,
                    }
                )
                continue

            pairs = _make_synthetic_rgb_pairs(int(n_slices), panel_size=384)
            msgs = build_medgemma2_multimodal_messages(
                slice_images_and_labels=pairs,
                prompt_text="Summarize any focal findings concisely in English.",
                max_soft_tokens=int(tokens_per_slice),
            )
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            try:
                inputs = vlm.processor.apply_chat_template(
                    msgs,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True,
                    return_tensors="pt",
                ).to(vlm.model.device)
                t_pre = time.perf_counter()
                with torch.inference_mode():
                    _ = vlm.model.generate(**inputs, max_new_tokens=1, do_sample=False)
                torch.cuda.synchronize()
                prefill_sec = time.perf_counter() - t_pre

                t_dec = time.perf_counter()
                with torch.inference_mode():
                    _ = vlm.model.generate(**inputs, max_new_tokens=int(max_new_tokens), do_sample=False)
                torch.cuda.synchronize()
                decode_sec = max(1e-4, time.perf_counter() - t_dec)

                peak_alloc_mb = float(torch.cuda.max_memory_allocated()) / (1024 ** 2)
                peak_res_mb = float(torch.cuda.max_memory_reserved()) / (1024 ** 2)
                rows.append(
                    {
                        "profile": profile,
                        "tokens_per_slice": int(tokens_per_slice),
                        "slice_count": int(n_slices),
                        "total_visual_tokens": int(n_slices) * int(tokens_per_slice),
                        "status": "OK",
                        "mode": "live_gpu",
                        "load_vram_mb": round(load_vram_mb, 1),
                        "peak_allocated_mb": round(peak_alloc_mb, 1),
                        "peak_reserved_mb": round(peak_res_mb, 1),
                        "total_vram_mb": round(total_vram_mb, 1),
                        "safe_within_headroom": bool(peak_res_mb <= safe_limit_mb),
                        "prefill_latency_sec": round(prefill_sec, 3),
                        "decode_latency_sec": round(decode_sec, 3),
                        "tokens_per_sec": round(float(max_new_tokens) / decode_sec, 2),
                    }
                )
                del inputs
            except RuntimeError as exc:
                is_oom = "out of memory" in str(exc).lower() or exc.__class__.__name__ == "OutOfMemoryError"
                if not is_oom:
                    raise
                oom_hit = True
                peak_alloc_mb = float(torch.cuda.max_memory_allocated()) / (1024 ** 2)
                peak_res_mb = float(torch.cuda.max_memory_reserved()) / (1024 ** 2)
                rows.append(
                    {
                        "profile": profile,
                        "tokens_per_slice": int(tokens_per_slice),
                        "slice_count": int(n_slices),
                        "total_visual_tokens": int(n_slices) * int(tokens_per_slice),
                        "status": "OOM_CAUGHT",
                        "mode": "live_gpu",
                        "load_vram_mb": round(load_vram_mb, 1),
                        "peak_allocated_mb": round(peak_alloc_mb, 1),
                        "peak_reserved_mb": round(peak_res_mb, 1),
                        "total_vram_mb": round(total_vram_mb, 1),
                        "safe_within_headroom": False,
                        "prefill_latency_sec": None,
                        "decode_latency_sec": None,
                        "tokens_per_sec": None,
                    }
                )
            finally:
                del pairs, msgs
                gc.collect()
                torch.cuda.empty_cache()
    finally:
        vlm.unload()
        gc.collect()
        torch.cuda.empty_cache()

    return rows


def run_kv_cache_profile_sweep(
    profile: str = "colab_t4",
    slice_counts: Sequence[int] = DEFAULT_SLICE_COUNTS,
    soft_tokens: Sequence[int] = DEFAULT_SOFT_TOKENS,
    max_new_tokens: int = 256,
    model_id: Optional[str] = None,
    dry_run: bool = False,
    simulate_vram_gb: Optional[float] = None,
    safe_headroom_ratio: float = 0.88,
) -> Dict[str, Any]:
    """Run KV-cache & vision-tower VRAM sweep across slice counts and soft-token budgets."""
    prof_key = str(profile or "colab_t4").strip().lower()
    if prof_key not in {"colab_t4", "hospital_24gb"}:
        raise ValueError(f"Unsupported profile '{profile}'. Expected 'colab_t4' or 'hospital_24gb'.")

    eff_vram_gb = float(simulate_vram_gb) if simulate_vram_gb is not None else (15.0 if prof_key == "colab_t4" else 24.0)
    ordered_slices = sorted(dict.fromkeys(int(s) for s in slice_counts if int(s) > 0))
    ordered_tokens = sorted(dict.fromkeys(int(t) for t in soft_tokens if int(t) > 0))

    all_rows: List[Dict[str, Any]] = []
    safe_ceilings: Dict[str, int] = {}

    for tok in ordered_tokens:
        if dry_run:
            tier_rows: List[Dict[str, Any]] = []
            oom_hit = False
            for n_sl in ordered_slices:
                # Instantiate minimal synthetic images to confirm pure-Python Pillow path works cleanly
                _ = _make_synthetic_rgb_pairs(1, panel_size=32)
                if oom_hit:
                    tier_rows.append(
                        {
                            "profile": prof_key,
                            "tokens_per_slice": tok,
                            "slice_count": n_sl,
                            "total_visual_tokens": n_sl * tok,
                            "status": "SKIPPED_AFTER_OOM",
                            "mode": "dry_run_analytic",
                            "load_vram_mb": None,
                            "peak_allocated_mb": None,
                            "peak_reserved_mb": None,
                            "total_vram_mb": round(eff_vram_gb * 1024.0, 1),
                            "safe_within_headroom": False,
                            "prefill_latency_sec": None,
                            "decode_latency_sec": None,
                            "tokens_per_sec": None,
                        }
                    )
                    continue
                row = _estimate_dry_run_row(
                    profile=prof_key,
                    n_slices=n_sl,
                    tokens_per_slice=tok,
                    max_new_tokens=max_new_tokens,
                    simulate_vram_gb=eff_vram_gb,
                    safe_headroom_ratio=safe_headroom_ratio,
                )
                tier_rows.append(row)
                if row["status"] == "OOM_CAUGHT":
                    oom_hit = True
        else:
            tier_rows = _run_live_gpu_tier(
                profile=prof_key,
                tokens_per_slice=tok,
                slice_counts=ordered_slices,
                max_new_tokens=max_new_tokens,
                model_id=model_id,
                safe_headroom_ratio=safe_headroom_ratio,
            )

        all_rows.extend(tier_rows)
        safe_vals = [int(r["slice_count"]) for r in tier_rows if r["status"] == "OK" and r.get("safe_within_headroom")]
        safe_ceilings[str(tok)] = max(safe_vals) if safe_vals else 0

    return {
        "schema_version": "4.0.0",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "profile": prof_key,
        "mode": "dry_run_analytic" if dry_run else "live_gpu",
        "simulate_vram_gb": eff_vram_gb if dry_run else None,
        "safe_headroom_ratio": float(safe_headroom_ratio),
        "slice_counts_tested": ordered_slices,
        "soft_tokens_tested": ordered_tokens,
        "safe_max_slices_by_tokens": safe_ceilings,
        "results": all_rows,
    }


def update_vlm_ceilings_file(
    profile_report: Dict[str, Any],
    ceilings_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """Update `max_slices_per_pass` in `vlm_ceilings.json` from a completed profiler report."""
    cpath = Path(ceilings_path) if ceilings_path is not None else DEFAULT_CEILINGS_PATH
    if cpath.is_file():
        data = json.loads(cpath.read_text(encoding="utf-8"))
    else:
        data = {"schema_version": "4.0.0", "profiles": {}}

    prof_key = str(profile_report["profile"])
    profs = data.setdefault("profiles", {})
    prof_entry = profs.setdefault(prof_key, {"soft_tokens": {}})
    soft_map = prof_entry.setdefault("soft_tokens", {})

    for tok_key, max_slices in (profile_report.get("safe_max_slices_by_tokens") or {}).items():
        slot = soft_map.setdefault(str(tok_key), {})
        slot["max_slices_per_pass"] = int(max_slices)
        slot["safe_headroom_ratio"] = float(profile_report.get("safe_headroom_ratio", 0.88))

    data["calibration_source"] = str(profile_report.get("mode", "live_gpu"))
    data["last_profiled_utc"] = str(profile_report.get("timestamp_utc") or datetime.now(timezone.utc).isoformat())
    cpath.parent.mkdir(parents=True, exist_ok=True)
    cpath.write_text(json.dumps(data, indent=2), encoding="utf-8")
    return data


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Profile MedGemma 2 E4B KV-cache & vision-tower VRAM ceilings.")
    parser.add_argument("--profile", default="colab_t4", choices=["colab_t4", "hospital_24gb"])
    parser.add_argument("--slice-counts", default="24,48,64,96,128,150,192,240")
    parser.add_argument("--soft-tokens", default="70,140")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--model-id", default=None)
    parser.add_argument("--dry-run", action="store_true", help="Run deterministic CPU analytic sweep without GPU/weights.")
    parser.add_argument("--simulate-vram-gb", type=float, default=None, help="Simulated VRAM budget (GB) for --dry-run.")
    parser.add_argument("--output-json", default=None, help="Optional JSON output path for full benchmark results.")
    parser.add_argument(
        "--update-ceilings",
        nargs="?",
        const=str(DEFAULT_CEILINGS_PATH),
        default=None,
        help="Optionally update config/vlm_ceilings.json (or specified path) with measured safe limits.",
    )
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    report = run_kv_cache_profile_sweep(
        profile=args.profile,
        slice_counts=_parse_int_list(args.slice_counts, DEFAULT_SLICE_COUNTS),
        soft_tokens=_parse_int_list(args.soft_tokens, DEFAULT_SOFT_TOKENS),
        max_new_tokens=args.max_new_tokens,
        model_id=args.model_id,
        dry_run=args.dry_run,
        simulate_vram_gb=args.simulate_vram_gb,
    )
    if args.output_json:
        out_p = Path(args.output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.update_ceilings:
        update_vlm_ceilings_file(report, ceilings_path=args.update_ceilings)
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
