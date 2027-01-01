"""
Quantization Parity Benchmark (`scripts/benchmark_quant_parity.py`, v4.1 Sprint 6).

Compares `e4b_bf16` (reference baseline), `e4b_nf4`, and `26b_moe_4bit` across:
  - sensitivity
  - false_positive_rate
  - json_schema_adherence
  - prefill_latency_sec
  - decode_latency_sec
  - peak_vram_mb

Pure Python (zero GPU or external ML packages required in `--dry-run`).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence


VARIANT_KEYS = ("e4b_bf16", "e4b_nf4", "26b_moe_4bit")
DEFAULT_REFERENCE_VARIANT = "e4b_bf16"


def compute_variant_metrics(records: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute sensitivity, FPR, JSON adherence, latency, and peak VRAM for one variant."""
    tp = fn = fp = tn = 0
    valid_json = 0
    prefills: List[float] = []
    decodes: List[float] = []
    vrams: List[float] = []

    for r in records:
        if not isinstance(r, dict):
            continue
        gt = bool(r.get("ground_truth_positive", False))
        pred = bool(r.get("predicted_positive", False))
        if gt and pred:
            tp += 1
        elif gt and not pred:
            fn += 1
        elif not gt and pred:
            fp += 1
        else:
            tn += 1

        if bool(r.get("valid_json_schema", False)):
            valid_json += 1
        if r.get("prefill_latency_sec") is not None:
            prefills.append(float(r["prefill_latency_sec"]))
        if r.get("decode_latency_sec") is not None:
            decodes.append(float(r["decode_latency_sec"]))
        if r.get("peak_vram_mb") is not None:
            vrams.append(float(r["peak_vram_mb"]))

    n = tp + fn + fp + tn
    sens = (tp / (tp + fn)) if (tp + fn) else 0.0
    fpr = (fp / (fp + tn)) if (fp + tn) else 0.0
    json_adh = (valid_json / n) if n else 0.0
    return {
        "sample_count": n,
        "tp": tp,
        "fn": fn,
        "fp": fp,
        "tn": tn,
        "sensitivity": round(sens, 6),
        "false_positive_rate": round(fpr, 6),
        "json_schema_adherence": round(json_adh, 6),
        "prefill_latency_sec": round(sum(prefills) / len(prefills), 4) if prefills else 0.0,
        "decode_latency_sec": round(sum(decodes) / len(decodes), 4) if decodes else 0.0,
        "peak_vram_mb": round(max(vrams), 2) if vrams else 0.0,
    }


def evaluate_quantization_parity(
    variant_metrics: Dict[str, Dict[str, Any]],
    reference_key: str = DEFAULT_REFERENCE_VARIANT,
    max_sensitivity_drop: float = 0.02,
    max_fpr_delta: float = 0.02,
    min_json_adherence: float = 0.98,
) -> Dict[str, Any]:
    """
    Compute deterministic parity deltas relative to `e4b_bf16` and apply pass/fail
    acceptance thresholds.
    """
    if reference_key not in variant_metrics:
        raise ValueError(f"Reference variant '{reference_key}' missing from variant_metrics.")
    ref = variant_metrics[reference_key]
    ref_prefill = float(ref.get("prefill_latency_sec") or 0.0)
    comparisons: Dict[str, Dict[str, Any]] = {}
    all_passed = True

    for key, m in variant_metrics.items():
        sens_drop = round(float(ref["sensitivity"]) - float(m["sensitivity"]), 6)
        fpr_delta = round(float(m["false_positive_rate"]) - float(ref["false_positive_rate"]), 6)
        json_delta = round(float(m["json_schema_adherence"]) - float(ref["json_schema_adherence"]), 6)
        vram_delta = round(float(m["peak_vram_mb"]) - float(ref["peak_vram_mb"]), 2)
        prefill_ratio = (
            round(float(m["prefill_latency_sec"]) / ref_prefill, 4)
            if ref_prefill > 0
            else 1.0
        )

        failures: List[str] = []
        if key != reference_key:
            if sens_drop > float(max_sensitivity_drop):
                failures.append(
                    f"sensitivity_drop {sens_drop:.4f} > max_sensitivity_drop {float(max_sensitivity_drop):.4f}"
                )
            if fpr_delta > float(max_fpr_delta):
                failures.append(
                    f"fpr_delta {fpr_delta:.4f} > max_fpr_delta {float(max_fpr_delta):.4f}"
                )
        if float(m["json_schema_adherence"]) < float(min_json_adherence):
            failures.append(
                f"json_schema_adherence {float(m['json_schema_adherence']):.4f} < min_json_adherence {float(min_json_adherence):.4f}"
            )

        passed = len(failures) == 0
        if not passed:
            all_passed = False

        comparisons[key] = {
            "metrics": m,
            "deltas_vs_reference": {
                "sensitivity_drop": sens_drop,
                "fpr_delta": fpr_delta,
                "json_adherence_delta": json_delta,
                "vram_delta_mb": vram_delta,
                "prefill_latency_ratio": prefill_ratio,
            },
            "passed": passed,
            "failure_reasons": failures,
        }

    return {
        "schema_version": "4.1.0-sprint6",
        "reference_variant": reference_key,
        "thresholds": {
            "max_sensitivity_drop": float(max_sensitivity_drop),
            "max_fpr_delta": float(max_fpr_delta),
            "min_json_adherence": float(min_json_adherence),
        },
        "parity_passed": all_passed,
        "variants": comparisons,
    }


def render_parity_markdown(report: Dict[str, Any]) -> str:
    """Render a clean Markdown benchmark table and gate verdict summary."""
    th = report["thresholds"]
    lines = [
        "# Quantization Parity Benchmark Report",
        "",
        f"- **Reference Baseline:** `{report['reference_variant']}`",
        f"- **Overall Verdict:** **{'PASS' if report['parity_passed'] else 'FAIL'}**",
        f"- **Acceptance Gates:** max sensitivity drop `<= {th['max_sensitivity_drop']:.2f}`, "
        f"max FPR delta `<= {th['max_fpr_delta']:.2f}`, min JSON adherence `>= {th['min_json_adherence']:.2f}`",
        "",
        "| Variant | Sens | Sens Drop | FPR | FPR Delta | JSON Adh | Prefill (s) | Decode (s) | Peak VRAM (MB) | Gate |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for key, info in report["variants"].items():
        m = info["metrics"]
        d = info["deltas_vs_reference"]
        verdict = "PASS" if info["passed"] else "FAIL"
        lines.append(
            f"| `{key}` | {m['sensitivity']:.4f} | {d['sensitivity_drop']:+.4f} | "
            f"{m['false_positive_rate']:.4f} | {d['fpr_delta']:+.4f} | "
            f"{m['json_schema_adherence']:.4f} | {m['prefill_latency_sec']:.2f} | "
            f"{m['decode_latency_sec']:.2f} | {m['peak_vram_mb']:.0f} | **{verdict}** |"
        )
    lines.append("")
    failed_any = [k for k, v in report["variants"].items() if not v["passed"]]
    if failed_any:
        lines.append("## Failure Reasons")
        for k in failed_any:
            for r in report["variants"][k]["failure_reasons"]:
                lines.append(f"- `{k}`: {r}")
        lines.append("")
    return "\n".join(lines)


def _dry_run_predictions() -> Dict[str, List[Dict[str, Any]]]:
    """Synthetic deterministic evaluation cohort (50 pos + 50 neg per variant)."""
    def _build(tp: int, fn: int, fp: int, tn: int, bad_json: int, prefill: float, decode: float, vram: float) -> List[Dict[str, Any]]:
        rows: List[Dict[str, Any]] = []
        for i in range(tp):
            rows.append({"ground_truth_positive": True, "predicted_positive": True, "valid_json_schema": True, "prefill_latency_sec": prefill, "decode_latency_sec": decode, "peak_vram_mb": vram})
        for i in range(fn):
            rows.append({"ground_truth_positive": True, "predicted_positive": False, "valid_json_schema": True, "prefill_latency_sec": prefill, "decode_latency_sec": decode, "peak_vram_mb": vram})
        for i in range(fp):
            rows.append({"ground_truth_positive": False, "predicted_positive": True, "valid_json_schema": True, "prefill_latency_sec": prefill, "decode_latency_sec": decode, "peak_vram_mb": vram})
        for i in range(tn):
            rows.append({"ground_truth_positive": False, "predicted_positive": False, "valid_json_schema": True, "prefill_latency_sec": prefill, "decode_latency_sec": decode, "peak_vram_mb": vram})
        for i in range(min(bad_json, len(rows))):
            rows[i]["valid_json_schema"] = False
        return rows

    return {
        "e4b_bf16": _build(tp=46, fn=4, fp=3, tn=47, bad_json=0, prefill=1.45, decode=2.10, vram=11420.0),
        "e4b_nf4": _build(tp=45, fn=5, fp=4, tn=46, bad_json=1, prefill=1.82, decode=2.65, vram=6480.0),
        "26b_moe_4bit": _build(tp=47, fn=3, fp=2, tn=48, bad_json=0, prefill=2.35, decode=3.10, vram=18950.0),
    }


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Benchmark quantization parity across E4B BF16, E4B NF4, and 26B MoE 4-bit.")
    p.add_argument("--predictions-json", default=None, help="JSON mapping variant_key -> list of prediction dicts.")
    p.add_argument("--max-sensitivity-drop", type=float, default=0.02)
    p.add_argument("--max-fpr-delta", type=float, default=0.02)
    p.add_argument("--min-json-adherence", type=float, default=0.98)
    p.add_argument("--output-json", default=None)
    p.add_argument("--output-md", default=None)
    p.add_argument("--dry-run", action="store_true", help="Run synthetic CPU parity verification.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.dry_run:
        preds_by_variant = _dry_run_predictions()
    elif args.predictions_json:
        preds_by_variant = json.loads(Path(args.predictions_json).read_text(encoding="utf-8"))
    else:
        print("Specify --dry-run or --predictions-json.", file=sys.stderr)
        return 2

    metrics_by_variant = {
        k: compute_variant_metrics(v) for k, v in preds_by_variant.items()
    }
    report = evaluate_quantization_parity(
        metrics_by_variant,
        reference_key=DEFAULT_REFERENCE_VARIANT,
        max_sensitivity_drop=args.max_sensitivity_drop,
        max_fpr_delta=args.max_fpr_delta,
        min_json_adherence=args.min_json_adherence,
    )
    md = render_parity_markdown(report)
    if args.output_json:
        pj = Path(args.output_json)
        pj.parent.mkdir(parents=True, exist_ok=True)
        pj.write_text(json.dumps(report, indent=2), encoding="utf-8")
    if args.output_md:
        pm = Path(args.output_md)
        pm.parent.mkdir(parents=True, exist_ok=True)
        pm.write_text(md, encoding="utf-8")
    print(f"[QUANT_PARITY] parity_passed={report['parity_passed']} | variants={list(report['variants'].keys())}")
    return 0 if report["parity_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
