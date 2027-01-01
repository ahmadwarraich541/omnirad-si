"""
Batch Clinical Validation Runner (`scripts/run_batch_validation.py`).

Processes a folder of real `.nii.gz` or DICOM CT cases (with optional ground-truth masks)
through `pipeline.run_end_to_end.run_end_to_end_pipeline`, isolates per-case errors, and
writes a B2B validation summary (`validation_summary.csv` and `validation_summary.json`):
  - `mean_dice`, `median_dice`, `mean_hd95_mm`, `mean_volume_error_pct`
  - `consensus_rate`, `pass_b_json_success_rate`
  - `peak_vram_mb`, `mean_runtime_sec`

Usage:
  python scripts/run_batch_validation.py --input-dir /path/to/imagesTr --gt-dir /path/to/labelsTr --prompt liver
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional


PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import load_config
from pipeline.ingest_preprocess import CT_WINDOW_PRESETS


def discover_scan_cases(input_dir: Path) -> List[Path]:
    """Discover `.nii`/`.nii.gz` files and DICOM slice subdirectories inside `input_dir`."""
    if not input_dir.is_dir():
        raise FileNotFoundError(f"Batch input directory does not exist: {input_dir}")

    cases: List[Path] = []
    for entry in sorted(input_dir.iterdir()):
        if entry.is_file() and (entry.name.lower().endswith(".nii.gz") or entry.name.lower().endswith(".nii")):
            cases.append(entry)
        elif entry.is_dir():
            if any(p.is_file() and p.suffix.lower() in (".dcm", "") for p in entry.iterdir()):
                cases.append(entry)
    return cases


def resolve_matching_gt_mask(scan_path: Path, gt_dir: Optional[Path]) -> Optional[Path]:
    """Find a matching NIfTI ground-truth mask inside `gt_dir` if present."""
    if gt_dir is None or not gt_dir.is_dir():
        return None
    stem = scan_path.name.replace(".nii.gz", "").replace(".nii", "")
    candidates = [
        gt_dir / f"{stem}.nii.gz",
        gt_dir / f"{stem}.nii",
        gt_dir / f"{stem}_gt_liver_mask.nii.gz",
        gt_dir / f"{stem}_mask.nii.gz",
    ]
    return next((c for c in candidates if c.is_file()), None)


def aggregate_validation_metrics(case_records: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Compute real cohort-level validation summary statistics without fabricating missing metrics."""
    total = len(case_records)
    completed = [r for r in case_records if r.get("status") == "COMPLETED"]
    dice_vals = [float(r["dice_score"]) for r in completed if r.get("dice_score") is not None]
    hd95_vals = [float(r["hd95_mm"]) for r in completed if r.get("hd95_mm") is not None]
    vol_err_vals = [float(r["volume_error_pct"]) for r in completed if r.get("volume_error_pct") is not None]
    vram_vals = [float(r["peak_vram_mb"]) for r in completed if r.get("peak_vram_mb") is not None]
    runtime_vals = [float(r["runtime_sec"]) for r in completed if r.get("runtime_sec") is not None]

    consensus_hits = sum(
        1
        for r in completed
        if any(tok in str(r.get("consensus_state", "")).upper() for tok in ("CONSENSUS", "CONCORDANT", "VERIFIED"))
    )
    pass_b_clean = sum(1 for r in completed if r.get("pass_b_json_success") is True)

    return {
        "total_cases": total,
        "completed_cases": len(completed),
        "failed_cases": total - len(completed),
        "mean_dice": round(statistics.mean(dice_vals), 4) if dice_vals else None,
        "median_dice": round(statistics.median(dice_vals), 4) if dice_vals else None,
        "mean_hd95_mm": round(statistics.mean(hd95_vals), 4) if hd95_vals else None,
        "mean_volume_error_pct": round(statistics.mean(vol_err_vals), 2) if vol_err_vals else None,
        "consensus_rate": round(consensus_hits / len(completed), 4) if completed else None,
        "pass_b_json_success_rate": round(pass_b_clean / len(completed), 4) if completed else None,
        "peak_vram_mb": round(max(vram_vals), 2) if vram_vals else None,
        "mean_runtime_sec": round(statistics.mean(runtime_vals), 2) if runtime_vals else None,
    }


def run_batch_validation(
    input_dir: str | Path,
    prompt: str = "liver",
    pathology_prompt: Optional[str] = None,
    window_preset: str = "soft_tissue",
    gt_dir: Optional[str | Path] = None,
    output_dir: Optional[str | Path] = None,
    enable_merlin: bool = False,
    anonymize_dicom: bool = False,
    max_cases: Optional[int] = None,
) -> Dict[str, Any]:
    from pipeline.run_end_to_end import run_end_to_end_pipeline

    cfg = load_config(apply_env=True)
    in_path = Path(input_dir).expanduser().resolve()
    gt_path = Path(gt_dir).expanduser().resolve() if gt_dir else None
    out_root = (
        Path(output_dir).expanduser().resolve()
        if output_dir
        else (cfg.data.outputs_dir / f"batch_validation_{prompt.replace(' ', '_')}").resolve()
    )
    out_root.mkdir(parents=True, exist_ok=True)

    cases = discover_scan_cases(in_path)
    if max_cases is not None and max_cases > 0:
        cases = cases[:max_cases]
    if not cases:
        raise FileNotFoundError(f"No .nii/.nii.gz files or DICOM series folders found in '{in_path}'.")

    records: List[Dict[str, Any]] = []
    for idx, scan_case in enumerate(cases, start=1):
        case_id = scan_case.name.replace(".nii.gz", "").replace(".nii", "")
        case_out = out_root / case_id
        gt_mask = resolve_matching_gt_mask(scan_case, gt_path)
        print(f"[Batch {idx}/{len(cases)}] Processing '{case_id}' (gt={gt_mask.name if gt_mask else 'None'})...")

        t0 = time.perf_counter()
        try:
            artifacts = run_end_to_end_pipeline(
                input_scan_path=scan_case,
                prompt=prompt,
                pathology_prompt=pathology_prompt,
                window_preset=window_preset,
                output_run_dir=case_out,
                ground_truth_mask_path=gt_mask,
                enable_merlin=enable_merlin,
                anonymize_dicom=anonymize_dicom,
            )
            runtime_s = round(time.perf_counter() - t0, 2)

            meas = json.loads(artifacts["measurements_json"].read_text(encoding="utf-8"))
            cons = json.loads(artifacts["consensus_json"].read_text(encoding="utf-8"))
            rep = json.loads(artifacts["report_json"].read_text(encoding="utf-8"))
            audit = json.loads(artifacts["audit_log_json"].read_text(encoding="utf-8"))

            gt_sum = meas.get("ground_truth_benchmark") or {}
            vram_trace = audit.get("gpu_vram_trace_mb", [])
            peak_vram = max(
                (float(v.get("reserved_mb", 0.0)) for v in vram_trace if isinstance(v, dict)),
                default=None,
            )
            pass_b_clean = "FALLBACK NOTICE" not in str(rep.get("uncertainty_and_limitations", ""))

            records.append(
                {
                    "case_id": case_id,
                    "status": "COMPLETED",
                    "dice_score": gt_sum.get("dice_score"),
                    "hd95_mm": gt_sum.get("hd95_mm"),
                    "volume_error_pct": gt_sum.get("volume_relative_error_pct"),
                    "consensus_state": cons.get("inter_model_agreement", {}).get("overall_agreement_state"),
                    "critic_status": audit.get("audit_status"),
                    "pass_b_json_success": pass_b_clean,
                    "peak_vram_mb": peak_vram,
                    "runtime_sec": runtime_s,
                    "error": "",
                }
            )
        except Exception as exc:
            records.append(
                {
                    "case_id": case_id,
                    "status": "FAILED",
                    "dice_score": None,
                    "hd95_mm": None,
                    "volume_error_pct": None,
                    "consensus_state": None,
                    "critic_status": None,
                    "pass_b_json_success": False,
                    "peak_vram_mb": None,
                    "runtime_sec": round(time.perf_counter() - t0, 2),
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )

    summary = aggregate_validation_metrics(records)
    summary_payload = {"summary": summary, "cases": records}

    json_out = out_root / "validation_summary.json"
    csv_out = out_root / "validation_summary.csv"
    json_out.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    fieldnames = [
        "case_id", "status", "dice_score", "hd95_mm", "volume_error_pct",
        "consensus_state", "critic_status", "pass_b_json_success",
        "peak_vram_mb", "runtime_sec", "error",
    ]
    with csv_out.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    print(f"Saved batch validation JSON: {json_out}")
    print(f"Saved batch validation CSV : {csv_out}")
    return summary_payload


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run batch validation over NIfTI/DICOM CT cases.")
    parser.add_argument("--input-dir", required=True, help="Directory containing .nii/.nii.gz scans or DICOM folders.")
    parser.add_argument("--gt-dir", default=None, help="Optional directory containing matching GT NIfTI masks.")
    parser.add_argument("--prompt", default="liver", help='Target anatomical prompt (default: "liver").')
    parser.add_argument("--pathology-prompt", default=None, help='Optional pathology prompt (e.g., "liver tumor").')
    parser.add_argument("--window", default="soft_tissue", choices=sorted(CT_WINDOW_PRESETS.keys()))
    parser.add_argument("--output-dir", default=None, help="Optional output directory for batch validation summary.")
    parser.add_argument("--max-cases", type=int, default=None, help="Optional cap on number of cases to run.")
    parser.add_argument("--enable-merlin", action="store_true", help="Enable Stanford Merlin 3D screening.")
    parser.add_argument("--anonymize-dicom", action="store_true", help="Anonymize DICOM PHI tags before processing.")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    args = _build_arg_parser().parse_args(argv)
    try:
        res = run_batch_validation(
            input_dir=args.input_dir,
            prompt=args.prompt,
            pathology_prompt=args.pathology_prompt,
            window_preset=args.window,
            gt_dir=args.gt_dir,
            output_dir=args.output_dir,
            enable_merlin=args.enable_merlin,
            anonymize_dicom=args.anonymize_dicom,
            max_cases=args.max_cases,
        )
    except Exception as exc:
        print(f"[ERROR] Batch validation failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(res["summary"], indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
