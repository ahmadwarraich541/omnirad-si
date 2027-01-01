"""
Standalone 3D CT VLM Evaluation Benchmark (`scripts/evaluate_3d_vlms.py`, v3.0).

Runs enabled 3D VLMs (`MedGemma 2`, `Merlin`, `CT-CHAT`, `Med3DVLM`, `M3D-LaMed`)
sequentially (one model in VRAM at a time) against a ground-truth clinical report
(e.g., `PA1.txt`), computes clinical entity recall/precision & false-positive rates,
and outputs JSON + Markdown comparison tables.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.profiles import get_compute_profile
from pipeline.vlm import MedGemma2VLM, Merlin3DModel, VLMVolumePrediction
from research_benchmarks import CTChat3DModel, M3DLaMedModel, Med3DVLMModel


ENTITY_KEYWORDS: Dict[str, tuple[str, ...]] = {
    "hepatic_lesions": ("liver", "hepatic", "metastases", "hypodense", "mass"),
    "renal_cyst": ("renal cyst", "kidney cyst", "cortical cyst", "bosniak"),
    "pancreatic_calcifications": ("pancreatic calcif", "calcific pancreatitis", "pancreas"),
    "gallstone": ("gallstone", "cholelithiasis", "calculus"),
    "ascites": ("ascites", "peritoneal fluid", "free fluid"),
    "pleural_effusion": ("pleural effusion",),
    "lung_nodule": ("pulmonary nodule", "lung nodule", "consolidation"),
    "steatosis": ("steatosis", "fatty liver"),
    "splenomegaly": ("splenomegaly",),
}


def extract_clinical_entities(report_text: str) -> List[str]:
    """Extract normalized clinical finding entities present in a radiology text report."""
    txt = str(report_text or "").lower()
    hits: List[str] = []
    for entity, patterns in ENTITY_KEYWORDS.items():
        if any(p in txt for p in patterns):
            hits.append(entity)
    return sorted(hits)


def score_prediction_against_ground_truth(
    pred: VLMVolumePrediction,
    ground_truth_text: str,
) -> Dict[str, Any]:
    """Compute entity-level recall, precision, and false-positive rate against ground truth."""
    gt_entities = set(extract_clinical_entities(ground_truth_text))
    combined_pred_text = pred.narrative_report + "\n" + "\n".join(pred.findings)
    pred_entities = set(extract_clinical_entities(combined_pred_text))

    tp = len(gt_entities & pred_entities)
    fp = len(pred_entities - gt_entities)
    fn = len(gt_entities - pred_entities)
    recall = round(tp / len(gt_entities), 3) if gt_entities else 1.0
    precision = round(tp / len(pred_entities), 3) if pred_entities else (1.0 if not gt_entities else 0.0)
    fp_rate = round(fp / max(len(pred_entities), 1), 3)

    return {
        "model_name": pred.model_name,
        "model_id": pred.model_id,
        "status": pred.status,
        "entity_recall": recall,
        "entity_precision": precision,
        "false_positive_rate": fp_rate,
        "matched_entities": sorted(gt_entities & pred_entities),
        "missed_entities": sorted(gt_entities - pred_entities),
        "false_positive_entities": sorted(pred_entities - gt_entities),
        "latency_sec": pred.latency_sec,
        "peak_vram_mb": pred.peak_vram_mb,
        "error": pred.error,
    }


def render_comparison_markdown(rows: Sequence[Dict[str, Any]]) -> str:
    lines = [
        "| Model | Model ID | Status | Recall | Precision | FP Rate | Latency (s) | Peak VRAM (MB) |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['model_name']} | `{r['model_id']}` | {r['status']} | "
            f"{r['entity_recall']} | {r['entity_precision']} | {r['false_positive_rate']} | "
            f"{r.get('latency_sec') or 'N/A'} | {r.get('peak_vram_mb') or 'N/A'} |"
        )
    return "\n".join(lines)


def run_benchmark(
    scan_path: Path,
    ground_truth_report_path: Path,
    output_dir: Path,
    profile_name: str = "hospital_24gb",
    region: str = "chest_abdomen",
    allow_research_benchmarks: bool = False,
) -> Dict[str, Any]:
    spec = get_compute_profile(profile_name)
    gt_text = ground_truth_report_path.read_text(encoding="utf-8")
    ctx = {"region": region, "lung_volume_cc": 2500.0 if "chest" in region else 0.0}

    candidates = [
        ("medgemma2", lambda: MedGemma2VLM(profile=profile_name), True),
        ("merlin", lambda: Merlin3DModel(), spec.enable_merlin),
        ("ct_chat", lambda: CTChat3DModel(), allow_research_benchmarks),
        ("med3dvlm", lambda: Med3DVLMModel(), allow_research_benchmarks),
        ("m3d_lamed", lambda: M3DLaMedModel(), allow_research_benchmarks),
    ]

    results: List[Dict[str, Any]] = []
    for _, factory, enabled in candidates:
        if not enabled:
            continue
        model = factory()
        try:
            pred = model.predict_volume(scan_path, context=ctx)
        finally:
            model.unload()
        results.append(score_prediction_against_ground_truth(pred, gt_text))

    output_dir.mkdir(parents=True, exist_ok=True)
    md = render_comparison_markdown(results)
    payload = {"profile": profile_name, "scan": str(scan_path), "results": results, "markdown_table": md}
    (output_dir / "vlm_benchmark.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (output_dir / "vlm_benchmark.md").write_text(md + "\n", encoding="utf-8")
    return payload


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Benchmark 3D CT VLMs against a ground-truth report.")
    parser.add_argument("--scan", required=True, help="Path to 3D CT NIfTI volume.")
    parser.add_argument("--gt-report", required=True, help="Path to ground-truth report text file (e.g. PA1.txt).")
    parser.add_argument("--output-dir", default="data/outputs/vlm_benchmark", help="Directory for output tables.")
    parser.add_argument("--profile", default="hospital_24gb", choices=["colab_t4", "hospital_24gb"])
    parser.add_argument("--region", default="chest_abdomen", choices=["abdomen", "chest", "chest_abdomen", "whole_body"])
    parser.add_argument("--allow-research-benchmarks", action="store_true", help="Explicitly include quarantined research-only benchmarks.")
    args = parser.parse_args(argv)

    payload = run_benchmark(
        scan_path=Path(args.scan),
        ground_truth_report_path=Path(args.gt_report),
        output_dir=Path(args.output_dir),
        profile_name=args.profile,
        region=args.region,
        allow_research_benchmarks=args.allow_research_benchmarks,
    )
    print(payload["markdown_table"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
