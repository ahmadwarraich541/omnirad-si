"""
Pure-Python MedASR Word Error Rate (WER), Character Error Rate (CER), and
Critical Clinical Token Error Rate Evaluator (`scripts/evaluate_medasr_wer.py`, v4.1 Sprint 6).

Tailored for local Pakistani English radiologist CT dictation clips.
Zero GPU or external ML dependencies required.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


LATERALITY_TOKENS = frozenset({
    "left", "right", "bilateral", "midline", "unilateral",
})

POLARITY_AND_CHANGE_TOKENS = frozenset({
    "no", "absent", "without", "negative", "positive", "new", "resolved",
    "enlarging", "regressing", "stable", "increased", "decreased",
})

UNIT_TOKENS = frozenset({
    "mm", "cm", "cc", "ml", "hu",
})

RADIOLOGY_TERM_TOKENS = frozenset({
    "nodule", "nodules", "mass", "masses", "lesion", "lesions", "cyst", "cysts",
    "effusion", "ascites", "calculus", "calculi", "stone", "stones", "hemorrhage",
    "hematoma", "metastasis", "metastases", "steatosis", "calcification", "calcifications",
    "pneumothorax", "atelectasis", "consolidation", "lymphadenopathy", "hydronephrosis",
    "thrombosis", "aneurysm", "fracture", "hepatic", "liver", "renal", "kidney",
    "pancreatic", "pancreas", "splenic", "spleen", "pulmonary", "lung", "pleural",
    "pericardial", "adrenal", "breast", "axillary", "mediastinal",
})

CRITICAL_CLINICAL_TOKENS = (
    LATERALITY_TOKENS | POLARITY_AND_CHANGE_TOKENS | UNIT_TOKENS | RADIOLOGY_TERM_TOKENS
)

_NUMBER_RE = re.compile(r"^[+-]?\d+(?:\.\d+)?$")
_TOKEN_SPLIT_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def normalize_text_tokens(text: str) -> List[str]:
    """Lowercase and tokenize text while preserving decimal numbers (e.g., `18.2`)."""
    cleaned = str(text or "").lower().replace("−", "-")
    return _TOKEN_SPLIT_RE.findall(cleaned)


def levenshtein_edit_counts(
    ref_seq: Sequence[str],
    hyp_seq: Sequence[str],
) -> Tuple[int, int, int, int]:
    """
    Compute exact Levenshtein distance and (distance, substitutions, deletions, insertions)
    via classic Wagner-Fischer dynamic programming.
    """
    n = len(ref_seq)
    m = len(hyp_seq)
    # Each cell stores (cost, subs, dels, ins)
    dp: List[List[Tuple[int, int, int, int]]] = [
        [(0, 0, 0, 0)] * (m + 1) for _ in range(n + 1)
    ]
    for i in range(1, n + 1):
        dp[i][0] = (i, 0, i, 0)
    for j in range(1, m + 1):
        dp[0][j] = (j, 0, 0, j)

    for i in range(1, n + 1):
        r_tok = ref_seq[i - 1]
        for j in range(1, m + 1):
            h_tok = hyp_seq[j - 1]
            if r_tok == h_tok:
                dp[i][j] = dp[i - 1][j - 1]
            else:
                sub = dp[i - 1][j - 1]
                dele = dp[i - 1][j]
                ins = dp[i][j - 1]
                c_sub = (sub[0] + 1, sub[1] + 1, sub[2], sub[3])
                c_del = (dele[0] + 1, dele[1], dele[2] + 1, dele[3])
                c_ins = (ins[0] + 1, ins[1], ins[2], ins[3] + 1)
                dp[i][j] = min(c_sub, c_del, c_ins, key=lambda x: x[0])

    return dp[n][m]


def extract_critical_clinical_tokens(text: str) -> List[str]:
    """Extract ordered laterality, numeric, unit, polarity, and core radiology tokens."""
    toks = normalize_text_tokens(text)
    return [t for t in toks if t in CRITICAL_CLINICAL_TOKENS or bool(_NUMBER_RE.match(t))]


def compute_wer(reference: str, hypothesis: str) -> Dict[str, Any]:
    ref_toks = normalize_text_tokens(reference)
    hyp_toks = normalize_text_tokens(hypothesis)
    dist, subs, dels, ins = levenshtein_edit_counts(ref_toks, hyp_toks)
    rate = (dist / len(ref_toks)) if ref_toks else (0.0 if not hyp_toks else 1.0)
    return {
        "wer": round(rate, 6),
        "distance": dist,
        "substitutions": subs,
        "deletions": dels,
        "insertions": ins,
        "ref_words": len(ref_toks),
        "hyp_words": len(hyp_toks),
    }


def compute_cer(reference: str, hypothesis: str) -> Dict[str, Any]:
    ref_chars = list(" ".join(normalize_text_tokens(reference)))
    hyp_chars = list(" ".join(normalize_text_tokens(hypothesis)))
    dist, subs, dels, ins = levenshtein_edit_counts(ref_chars, hyp_chars)
    rate = (dist / len(ref_chars)) if ref_chars else (0.0 if not hyp_chars else 1.0)
    return {
        "cer": round(rate, 6),
        "distance": dist,
        "substitutions": subs,
        "deletions": dels,
        "insertions": ins,
        "ref_chars": len(ref_chars),
        "hyp_chars": len(hyp_chars),
    }


def compute_critical_clinical_token_error_rate(reference: str, hypothesis: str) -> Dict[str, Any]:
    ref_crit = extract_critical_clinical_tokens(reference)
    hyp_crit = extract_critical_clinical_tokens(hypothesis)
    dist, subs, dels, ins = levenshtein_edit_counts(ref_crit, hyp_crit)
    rate = (dist / len(ref_crit)) if ref_crit else (0.0 if not hyp_crit else 1.0)
    return {
        "critical_clinical_token_error_rate": round(rate, 6),
        "distance": dist,
        "substitutions": subs,
        "deletions": dels,
        "insertions": ins,
        "ref_critical_tokens": len(ref_crit),
        "hyp_critical_tokens": len(hyp_crit),
    }


def evaluate_dictation_samples(samples: Sequence[Dict[str, str]]) -> Dict[str, Any]:
    """Compute micro-averaged corpus WER, CER, and Critical Clinical Token Error Rate."""
    tot_w_dist = tot_w_ref = 0
    tot_c_dist = tot_c_ref = 0
    tot_k_dist = tot_k_ref = 0
    per_sample: List[Dict[str, Any]] = []

    for idx, sample in enumerate(samples):
        clip_id = str(sample.get("clip_id") or f"clip_{idx + 1:03d}")
        ref = str(sample.get("reference") or "")
        hyp = str(sample.get("hypothesis") or "")
        w = compute_wer(ref, hyp)
        c = compute_cer(ref, hyp)
        k = compute_critical_clinical_token_error_rate(ref, hyp)

        tot_w_dist += w["distance"]
        tot_w_ref += w["ref_words"]
        tot_c_dist += c["distance"]
        tot_c_ref += c["ref_chars"]
        tot_k_dist += k["distance"]
        tot_k_ref += k["ref_critical_tokens"]

        per_sample.append({
            "clip_id": clip_id,
            "accent_tag": str(sample.get("accent_tag") or "pakistani_english"),
            "reference": ref,
            "hypothesis": hyp,
            "wer": w["wer"],
            "cer": c["cer"],
            "critical_clinical_token_error_rate": k["critical_clinical_token_error_rate"],
            "word_edits": w,
            "critical_edits": k,
        })

    return {
        "schema_version": "4.1.0-sprint6",
        "sample_count": len(per_sample),
        "corpus_wer": round((tot_w_dist / tot_w_ref), 6) if tot_w_ref else 0.0,
        "corpus_cer": round((tot_c_dist / tot_c_ref), 6) if tot_c_ref else 0.0,
        "corpus_critical_clinical_token_error_rate": (
            round((tot_k_dist / tot_k_ref), 6) if tot_k_ref else 0.0
        ),
        "totals": {
            "word_distance": tot_w_dist,
            "word_ref": tot_w_ref,
            "char_distance": tot_c_dist,
            "char_ref": tot_c_ref,
            "critical_distance": tot_k_dist,
            "critical_ref": tot_k_ref,
        },
        "samples": per_sample,
    }


def _dry_run_pakistani_english_samples() -> List[Dict[str, str]]:
    """Synthetic Pakistani English radiologist CT dictation clips for offline CPU verification."""
    return [
        {
            "clip_id": "pk_rad_001",
            "accent_tag": "pakistani_english",
            "reference": "Right hepatic lobe hypodense lesion measuring 24.5 mm with mean attenuation 42 HU.",
            "hypothesis": "Right hepatic lobe hypodense lesion measuring 24.5 mm with mean attenuation 42 HU.",
        },
        {
            "clip_id": "pk_rad_002",
            "accent_tag": "pakistani_english",
            "reference": "No pleural effusion or pneumothorax bilaterally.",
            "hypothesis": "No pleural effusion or pneumothorax bilateral.",
        },
        {
            "clip_id": "pk_rad_003",
            "accent_tag": "pakistani_english",
            "reference": "Left renal cortical cyst measuring 16.0 mm stable compared to prior study.",
            "hypothesis": "Left renal cortical cyst measuring 16.0 mm stable compared with prior study.",
        },
        {
            "clip_id": "pk_rad_004",
            "accent_tag": "pakistani_english",
            "reference": "Acute right basal ganglia hemorrhage measuring 18.2 cc without midline shift.",
            "hypothesis": "Acute right basal ganglia hemorrhage measuring 18.2 cc without midline shift.",
        },
        {
            "clip_id": "pk_rad_005",
            "accent_tag": "pakistani_english",
            "reference": "Small 6.4 mm left lower lobe pulmonary nodule appears stable.",
            "hypothesis": "Small 6.4 mm right lower lobe pulmonary nodule appears stable.",
        },
    ]


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Evaluate MedASR WER, CER, and Critical Clinical Token Error Rate.")
    p.add_argument("--manifest-json", default=None, help="JSON list of {clip_id, reference, hypothesis} dicts.")
    p.add_argument("--output-json", default=None, help="Optional output path for JSON evaluation summary.")
    p.add_argument("--dry-run", action="store_true", help="Run offline synthetic Pakistani English dictation benchmark.")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.dry_run:
        samples = _dry_run_pakistani_english_samples()
    elif args.manifest_json:
        raw = json.loads(Path(args.manifest_json).read_text(encoding="utf-8"))
        samples = raw if isinstance(raw, list) else raw.get("samples", [])
    else:
        print("Specify --dry-run or --manifest-json.", file=sys.stderr)
        return 2

    report = evaluate_dictation_samples(samples)
    if args.output_json:
        out_p = Path(args.output_json)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(
        f"[MEDASR_WER] samples={report['sample_count']} | "
        f"WER={report['corpus_wer']:.4f} | CER={report['corpus_cer']:.4f} | "
        f"CriticalTokenErr={report['corpus_critical_clinical_token_error_rate']:.4f}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
