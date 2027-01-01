"""
Offline CPU Unit Tests for OmniRad SI v4.1.0 — Sprint 7 (`tests/test_v40_sprint7.py`).

Verifies:
  1. `pipeline/feedback_logger.py`:
       - fail-closed consent checks (`False`, `None`, `"true"`, `1`, empty IDs)
       - raw PII key rejection (top-level & nested)
       - free-text PII scrubbing + strict blocking mode
       - `ACCEPT`, `EDIT` (before/after diff), `REJECT` (reason code) logging + snapshot SHA-256 verification
       - zero lazy import during standard `import pipeline.run_end_to_end`
  2. `scripts/train_medgemma_verifier_lora.py`:
       - fail-closed snapshot loader rejecting unconsented records
       - subword-safe `6:1` vs `1.0` vs `-100` weight masks (offset map & subword fallback)
       - `6x` higher weighted loss on missed positive tokens vs negative tokens
       - mandatory post-LoRA recalibration + parity promotion gate (PASS & FAIL)
       - `--dry-run` CLI execution producing `lora_manifest.json`
  3. `research_benchmarks/voxtell_sandbox.py`:
       - `PRODUCTION_DISABLED is True`
       - exact 3D Dice, ASSD, HD95 math
       - AST isolation scan asserting zero `research_benchmarks` or `voxtell` imports in `pipeline/` or `config/`
       - `--dry-run` CLI execution
  4. Final `"4.1.0"` release stamp in `pipeline/run_end_to_end.py`.
"""

from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class TestSprint7FeedbackLogger(unittest.TestCase):
    def _base_kwargs(self) -> dict:
        return {
            "consent_verified": True,
            "consent_record_id": "IRB-2027-01",
            "deidentified_study_id": "ANON_STUDY_001",
            "action": "ACCEPT",
            "finding_id": "hep_01",
            "region": "abdomen",
            "z_slice": 54,
            "source_detector": "hu_gate",
            "verifier_status": "VERIFIED_FINDING",
            "operating_point": "balanced_youden",
        }

    def test_fail_closed_consent_and_ids(self) -> None:
        from pipeline.feedback_logger import OfflineFeedbackLogger

        with tempfile.TemporaryDirectory() as td:
            logger = OfflineFeedbackLogger(Path(td) / "fb.jsonl")
            for bad_consent in (False, None, "true", 1, 0):
                kw = self._base_kwargs()
                kw["consent_verified"] = bad_consent
                with self.assertRaises(ValueError):
                    logger.log_feedback(**kw)

            for bad_key in ("consent_record_id", "deidentified_study_id"):
                kw = self._base_kwargs()
                kw[bad_key] = "   "
                with self.assertRaises(ValueError):
                    logger.log_feedback(**kw)

    def test_pii_keys_rejected_and_freetext_scrubbed_or_blocked(self) -> None:
        from pipeline.feedback_logger import OfflineFeedbackLogger

        with tempfile.TemporaryDirectory() as td:
            logger = OfflineFeedbackLogger(Path(td) / "fb.jsonl", strict_block_text_pii=False)
            for pii_k in ("PatientName", "PatientBirthDate", "MRN", "CNIC", "PIN", "phone", "email"):
                kw = self._base_kwargs()
                kw["extra_metadata"] = {"nested": {pii_k: "secret"}}
                with self.assertRaises(ValueError):
                    logger.log_feedback(**kw)

            kw = self._base_kwargs()
            kw["notes"] = "Contact dr.ali@hospital.org or CNIC: 35202-1234567-1"
            rec = logger.log_feedback(**kw)
            self.assertNotIn("dr.ali@hospital.org", rec["notes"])
            self.assertNotIn("35202-1234567-1", rec["notes"])
            self.assertIn("[REDACTED_EMAIL]", rec["notes"])

            strict_logger = OfflineFeedbackLogger(Path(td) / "strict.jsonl", strict_block_text_pii=True)
            with self.assertRaises(ValueError):
                strict_logger.log_feedback(**kw)

    def test_accept_edit_reject_and_snapshot_checksum(self) -> None:
        from pipeline.feedback_logger import OfflineFeedbackLogger, verify_snapshot_checksum

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            logger = OfflineFeedbackLogger(td_p / "fb.jsonl")
            logger.log_feedback(**self._base_kwargs())

            kw_edit = self._base_kwargs()
            kw_edit["action"] = "EDIT"
            kw_edit["edit_diff"] = {"before": {"diameter_mm": 12.0}, "after": {"diameter_mm": 14.5}}
            logger.log_feedback(**kw_edit)

            kw_rej = self._base_kwargs()
            kw_rej["action"] = "REJECT"
            kw_rej["reject_reason"] = "false_positive_vessel"
            logger.log_feedback(**kw_rej)

            snap = logger.export_snapshot(td_p / "snaps", version_tag="v1", export_parquet=True)
            self.assertEqual(snap["record_count"], 3)
            self.assertEqual(snap["action_counts"], {"ACCEPT": 1, "EDIT": 1, "REJECT": 1})
            self.assertTrue(snap["online_weight_mutation_prohibited"])
            self.assertIn(snap["parquet_status"], {"EXPORTED", "SKIPPED_PYARROW_UNAVAILABLE"})

            check = verify_snapshot_checksum(snap["snapshot_jsonl_path"], snap["manifest_path"])
            self.assertTrue(check["valid"])

            # Tamper detection
            Path(snap["snapshot_jsonl_path"]).write_text("{\"tampered\":true}\n", encoding="utf-8")
            check_bad = verify_snapshot_checksum(snap["snapshot_jsonl_path"], snap["manifest_path"])
            self.assertFalse(check_bad["valid"])

    def test_zero_lazy_import_on_standard_pipeline(self) -> None:
        code = (
            "import sys; "
            f"sys.path.insert(0, r'{PROJECT_ROOT}'); "
            "import pipeline.run_end_to_end; "
            "assert 'pipeline.feedback_logger' not in sys.modules; "
            "assert 'research_benchmarks.voxtell_sandbox' not in sys.modules; "
            "assert 'voxtell' not in sys.modules; "
            "print('CLEAN_ISOLATION')"
        )
        proc = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, check=True)
        self.assertIn("CLEAN_ISOLATION", proc.stdout)


class TestSprint7LoRATrainer(unittest.TestCase):
    def test_snapshot_loader_rejects_unconsented_record(self) -> None:
        from scripts.train_medgemma_verifier_lora import load_and_validate_feedback_snapshot

        with tempfile.TemporaryDirectory() as td:
            bad_jsonl = Path(td) / "bad.jsonl"
            bad_jsonl.write_text(
                json.dumps({
                    "consent_verified": False,
                    "consent_record_id": "IRB-1",
                    "deidentified_study_id": "S1",
                    "action": "ACCEPT",
                }) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                load_and_validate_feedback_snapshot(bad_jsonl)

    def test_asymmetric_subword_weight_mask_and_6x_loss_ratio(self) -> None:
        from scripts.train_medgemma_verifier_lora import (
            build_asymmetric_token_weight_mask,
            compute_asymmetric_presence_loss_pure,
        )

        # Subword concatenation fallback splitting "VERIFIED_FINDING"
        tokens = ["PROMPT", ":", '{"verdict":"', "VER", "IFIED", "_", "FIND", "ING", '"}']
        labels = [-100, -100, 1, 2, 3, 4, 5, 6, 7]
        weights = build_asymmetric_token_weight_mask(tokens, labels, pos_token_weight=6.0, neg_token_weight=1.0)
        self.assertEqual(weights[0], 0.0)
        self.assertEqual(weights[1], 0.0)
        self.assertEqual(weights[2], 1.0)
        self.assertEqual(weights[3:8], [6.0, 6.0, 6.0, 6.0, 6.0])
        self.assertEqual(weights[8], 1.0)

        # Explicit token_offsets path
        full = "ok VERIFIED_FINDING end"
        off_tokens = ["ok", " ", "VERIFIED_", "FINDING", " ", "end"]
        off_spans = [(0, 2), (2, 3), (3, 12), (12, 19), (19, 20), (20, 23)]
        off_labels = [-100, -100, 10, 11, 12, 13]
        off_weights = build_asymmetric_token_weight_mask(
            off_tokens, off_labels, full_text=full, token_offsets=off_spans, pos_token_weight=6.0, neg_token_weight=1.0
        )
        self.assertEqual(off_weights, [0.0, 0.0, 6.0, 6.0, 1.0, 1.0])

        # Exact 6x weighted contribution on identical per-token CE loss
        stats = compute_asymmetric_presence_loss_pure(
            per_token_ce_losses=[1.0, 1.0],
            labels=[1, 2],
            weights=[6.0, 1.0],
            pos_token_weight_threshold=1.0,
        )
        self.assertAlmostEqual(stats["positive_weighted_loss"] / stats["negative_weighted_loss"], 6.0, places=5)

    def test_post_lora_promotion_gate_pass_and_fail_and_dry_run_cli(self) -> None:
        from scripts.train_medgemma_verifier_lora import (
            _build_synthetic_dry_run_cohorts,
            run_post_lora_promotion_gate,
        )

        cal_recs, parity_preds = _build_synthetic_dry_run_cohorts()
        with tempfile.TemporaryDirectory() as td:
            ok_man = run_post_lora_promotion_gate(cal_recs, parity_preds, output_dir=Path(td) / "ok")
            self.assertTrue(ok_man["promotion_eligible"])
            self.assertTrue(Path(ok_man["manifest_path"]).is_file())

            # Fail 1: insufficient positives -> UNCALIBRATED
            fail_cal = run_post_lora_promotion_gate(cal_recs[:4], parity_preds, output_dir=Path(td) / "fail_cal")
            self.assertFalse(fail_cal["promotion_eligible"])
            self.assertTrue(any("not_calibrated" in r for r in fail_cal["promotion_failure_reasons"]))

            # Fail 2: degraded sensitivity -> parity failure
            bad_parity = {
                "e4b_bf16": parity_preds["e4b_bf16"],
                "lora_candidate": [
                    {**r, "predicted_positive": False} if i < 10 and r["ground_truth_positive"] else r
                    for i, r in enumerate(parity_preds["lora_candidate"])
                ],
            }
            fail_par = run_post_lora_promotion_gate(cal_recs, bad_parity, output_dir=Path(td) / "fail_par")
            self.assertFalse(fail_par["promotion_eligible"])
            self.assertTrue(any("parity_fail" in r for r in fail_par["promotion_failure_reasons"]))

            # CLI --dry-run
            cli_out = Path(td) / "cli_out"
            proc = subprocess.run(
                [sys.executable, "-B", str(PROJECT_ROOT / "scripts" / "train_medgemma_verifier_lora.py"), "--dry-run", "--output-dir", str(cli_out)],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("promotion_eligible=True", proc.stdout)
            self.assertTrue((cli_out / "lora_manifest.json").is_file())


class TestSprint7ResearchSandboxAndRelease(unittest.TestCase):
    def test_ast_isolation_no_research_or_voxtell_imports_in_production(self) -> None:
        violations = []
        for sub in ("pipeline", "config"):
            for cur, dirs, files in os.walk(PROJECT_ROOT / sub):
                dirs[:] = [d for d in dirs if d != "__pycache__"]
                for fn in files:
                    if not fn.endswith(".py"):
                        continue
                    fp = Path(cur) / fn
                    tree = ast.parse(fp.read_text(encoding="utf-8"), filename=str(fp))
                    for node in ast.walk(tree):
                        if isinstance(node, ast.Import):
                            for alias in node.names:
                                top = alias.name.split(".")[0].lower()
                                if top in {"research_benchmarks", "voxtell"}:
                                    violations.append(f"{fp}: import {alias.name}")
                        elif isinstance(node, ast.ImportFrom):
                            mod = (node.module or "").split(".")[0].lower()
                            if mod in {"research_benchmarks", "voxtell"}:
                                violations.append(f"{fp}: from {node.module} import ...")
        self.assertEqual(violations, [], msg=f"Research sandbox leaked into production:\n{violations}")

    def test_voxtell_sandbox_metrics_and_dry_run_cli(self) -> None:
        from research_benchmarks.voxtell_sandbox import (
            PRODUCTION_DISABLED,
            _make_sphere_mask,
            compute_binary_dice_3d,
            compute_surface_distance_metrics_3d,
        )

        self.assertTrue(PRODUCTION_DISABLED)
        s1 = _make_sphere_mask((12, 12, 12), (6, 6, 6), 2.5)
        s2 = _make_sphere_mask((12, 12, 12), (7, 6, 6), 2.5)
        self.assertEqual(compute_binary_dice_3d(s1, s1), 1.0)
        self.assertEqual(compute_surface_distance_metrics_3d(s1, s1), {"assd_mm": 0.0, "hd95_mm": 0.0})
        self.assertGreater(compute_surface_distance_metrics_3d(s1, s2)["hd95_mm"], 0.0)

        with tempfile.TemporaryDirectory() as td:
            out_j = Path(td) / "voxtell.json"
            proc = subprocess.run(
                [sys.executable, "-B", str(PROJECT_ROOT / "research_benchmarks" / "voxtell_sandbox.py"), "--dry-run", "--output-json", str(out_j)],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("production_disabled=True", proc.stdout)
            data = json.loads(out_j.read_text(encoding="utf-8"))
            self.assertEqual(len(data["cases"]), 3)

    def test_v410_release_stamp(self) -> None:
        src = (PROJECT_ROOT / "pipeline" / "run_end_to_end.py").read_text(encoding="utf-8")
        self.assertIn('PIPELINE_VERSION = "4.1.1"', src)
        self.assertIn('"pipeline_version": PIPELINE_VERSION', src)


if __name__ == "__main__":
    unittest.main()
