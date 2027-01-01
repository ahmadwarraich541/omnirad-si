"""
Offline Pure-Python CPU Unit Tests for OmniRad SI v4.1 Sprint 4.5 (`tests/test_v40_sprint45.py`).

Validates:
  1. Stratified K-fold cross-fitting (`method="auto"`, `k_folds=5`) auto-selects lowest OOF
     Brier/ECE calibrator across `platt`, `temperature`, `isotonic` and enforces monotonic
     operating points (`high_sensitivity_screening <= balanced_youden <= high_specificity_triage`)
  2. Default `min_positives=15` guard keeps under-sampled classes `UNCALIBRATED` with zero
     fabricated thresholds
  3. `--operating-point` switching changes positive decisions on borderline scores and renders
     provenance in HTML report badge
  4. `CoarseGlobalMultiLabelDetector` degrades cleanly with `UnableToAssessFlag(MODEL_WEIGHTS_UNAVAILABLE)`
     and `0.0 MB` extra VRAM when checkpoint weights are absent
  5. Positive coarse recall triggers route properly without overwriting dedicated native-resolution
     detector measurements in `deduplicate_canonical_findings`
  6. Offline ASL trainer (`scripts/train_coarse_ml_decoder.py`) shifts easy negatives (`p < 0.05`
     -> zero negative loss) and completes `--dry-run` forward/loss/backward smoke test (<20 MB)
"""

from __future__ import annotations

import sys
import tempfile
import time
import unittest
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.calibration import CalibrationAdapter, fit_calibration_artifact
from pipeline.detectors.coarse_global_ml_decoder import CoarseGlobalMultiLabelDetector
from pipeline.detectors.hu_candidate_adapter import deduplicate_canonical_findings
from pipeline.report_exporter import build_draft_report_html
from pipeline.schemas import CandidateFinding
from scripts.train_coarse_ml_decoder import (
    compute_asymmetric_loss_pure_python,
    run_dry_run_training_smoke,
)


def _make_cohort(n_pos: int = 40, n_neg: int = 40) -> List[dict]:
    records: List[dict] = []
    for i in range(n_neg):
        # Negative raw scores mostly in [0.05, 0.52] with mild overlap
        s = 0.05 + (0.47 * i / max(1, n_neg - 1))
        records.append(
            {
                "detector_name": "coarse_global_ml_decoder",
                "finding_category": "pleural_effusion",
                "raw_score": round(s, 4),
                "label": 0,
            }
        )
    for i in range(n_pos):
        # Positive raw scores mostly in [0.38, 0.96] with mild overlap
        s = 0.38 + (0.58 * i / max(1, n_pos - 1))
        records.append(
            {
                "detector_name": "coarse_global_ml_decoder",
                "finding_category": "pleural_effusion",
                "raw_score": round(s, 4),
                "label": 1,
            }
        )
    return records


class TestV41Sprint45CalibrationAndMLDecoder(unittest.TestCase):
    def test_cross_fitted_calibration_auto_selects_best_and_monotonic_operating_points(self) -> None:
        cohort = _make_cohort(n_pos=40, n_neg=40)
        with tempfile.TemporaryDirectory() as tmp:
            art_path = Path(tmp) / "cal_auto.json"
            art = fit_calibration_artifact(
                records=cohort,
                method="auto",
                artifact_id="crossfit_v45_test",
                k_folds=5,
                min_positives=15,
                output_path=art_path,
            )
            self.assertEqual(art["status"], "CALIBRATED")
            self.assertEqual(art["calibration_sample_n"], 80)
            entry = art["tables"]["coarse_global_ml_decoder::pleural_effusion"]
            self.assertEqual(entry["status"], "CALIBRATED")
            self.assertEqual(entry["oof_metrics"]["k_folds"], 5)
            self.assertIn(entry["selected_method"], {"platt", "temperature", "isotonic"})
            self.assertEqual(set(entry["oof_metrics"]["candidates"].keys()), {"platt", "temperature", "isotonic"})

            ops = entry["operating_points"]
            t_sens = ops["high_sensitivity_screening"]["threshold"]
            t_youd = ops["balanced_youden"]["threshold"]
            t_spec = ops["high_specificity_triage"]["threshold"]
            self.assertLessEqual(t_sens, t_youd)
            self.assertLessEqual(t_youd, t_spec)
            self.assertGreaterEqual(ops["high_sensitivity_screening"]["sensitivity"], 0.95)
            self.assertGreaterEqual(ops["high_specificity_triage"]["specificity"], 0.95)

            adapter = CalibrationAdapter.from_json_path(art_path, operating_point="balanced_youden")
            t0 = time.perf_counter()
            for _ in range(50):
                _ = adapter.calibrate("coarse_global_ml_decoder", "pleural_effusion", 0.62)
            elapsed_ms_per_call = ((time.perf_counter() - t0) * 1000.0) / 50.0
            self.assertLess(elapsed_ms_per_call, 1.0)

    def test_min_positives_15_guard_enforced_by_default(self) -> None:
        small_cohort = _make_cohort(n_pos=14, n_neg=10)
        art = fit_calibration_artifact(small_cohort, method="auto", artifact_id="too_small")
        self.assertEqual(art["status"], "UNCALIBRATED")
        entry = art["tables"]["coarse_global_ml_decoder::pleural_effusion"]
        self.assertEqual(entry["status"], "UNCALIBRATED")
        self.assertEqual(entry["operating_points"], {})
        self.assertIn("insufficient_positives", entry["reason"])

        adapter = CalibrationAdapter.from_dict(art)
        op_info = adapter.get_operating_point_info("coarse_global_ml_decoder", "pleural_effusion")
        self.assertIsNone(op_info["threshold"])
        self.assertEqual(op_info["status"], "UNCALIBRATED")

    def test_operating_point_switching_changes_positive_decisions_and_renders_in_html(self) -> None:
        art = fit_calibration_artifact(
            _make_cohort(n_pos=40, n_neg=40),
            method="platt",
            artifact_id="switch_test",
            k_folds=5,
            min_positives=15,
        )
        ad_sens = CalibrationAdapter.from_dict(art, operating_point="high_sensitivity_screening")
        ad_spec = CalibrationAdapter.from_dict(art, operating_point="high_specificity_triage")

        # Score 0.45 sits inside the overlap region: positive in screening, negative in high-specificity triage
        pos_sens, cal_s, meta_s = ad_sens.is_positive_at_operating_point(
            "coarse_global_ml_decoder", "pleural_effusion", 0.45
        )
        pos_spec, _, meta_p = ad_spec.is_positive_at_operating_point(
            "coarse_global_ml_decoder", "pleural_effusion", 0.45
        )
        self.assertTrue(pos_sens)
        self.assertFalse(pos_spec)
        self.assertEqual(meta_s["threshold_source"], "calibrated_oof")
        self.assertLessEqual(meta_s["threshold_used"], meta_p["threshold_used"])
        self.assertEqual(cal_s.status, "CALIBRATED")

        html_out = build_draft_report_html(
            report={
                "technique": "3D CAP CT",
                "clinical_indication": "Screening",
                "findings": "No acute abnormality identified.",
                "impression": ["1. No acute abnormality identified."],
                "uncertainty_and_limitations": "Draft awaiting radiologist review.",
                "calibration_metadata": {
                    "artifact_id": "switch_test",
                    "status": "CALIBRATED",
                    "operating_point": "high_sensitivity_screening",
                },
            },
            measurements_payload={"study_metadata": {"modality": "CT"}},
            consensus=None,
            audit_log={"numeric_guard_status": "PASSED", "operating_point": "high_sensitivity_screening"},
        )
        self.assertIn("OP: high_sensitivity_screening", html_out)
        self.assertIn("CALIBRATED", html_out)

    def test_coarse_ml_decoder_missing_weights_emits_unable_to_assess_zero_vram(self) -> None:
        det = CoarseGlobalMultiLabelDetector(checkpoint_path=Path("E:/nonexistent/ml_decoder_head.pt"))
        self.assertFalse(det.is_available())
        out = det.detect(native_ref=None, organ_label_map_coarse=None)
        self.assertEqual(out.status, "UNABLE_TO_ASSESS")
        self.assertEqual(out.candidates, ())
        self.assertEqual(out.metadata["extra_vram_mb"], 0.0)
        self.assertEqual(len(out.unable_flags), 1)
        self.assertEqual(out.unable_flags[0].reason_code, "MODEL_WEIGHTS_UNAVAILABLE")

    def test_coarse_ml_decoder_positive_triggers_slab_without_overwriting_native_metrics(self) -> None:
        audit_bucket: List[dict] = []
        det = CoarseGlobalMultiLabelDetector(
            infer_fn=lambda feats: {
                "pleural_effusion": 0.91,
                "gross_thoracoabdominal_mass": 0.88,
                "ascites": 0.12,
            },
            audit_bucket=audit_bucket,
        )
        out = det.detect(
            native_ref=None,
            organ_label_map_coarse=None,
            context={"series_uid": "SE1", "volume_hu_coarse": [[[20.0, 40.0]]]},
        )
        self.assertEqual(out.status, "COMPLETED")
        self.assertEqual(len(out.candidates), 2)
        self.assertEqual(len(audit_bucket), 1)
        self.assertEqual(audit_bucket[0]["stage"], "coarse_global_ml_decoder")
        for c in out.candidates:
            self.assertEqual(c.source_detector, "coarse_global_ml_decoder")
            self.assertTrue(c.metadata.get("recall_trigger_only"))

        native_hepatic = CandidateFinding(
            finding_id="abd_hep_z24_1",
            region="abdomen",
            series_uid="SE1",
            source_detector="det_hu_hepatic_mass",
            finding_type="gross thoracoabdominal mass",
            anatomical_location="abdomen",
            peak_z_coarse=24,
            max_3d_diameter_mm=40.0,
            volume_cc=28.5,
            mean_hu=42.0,
        )
        dedup = deduplicate_canonical_findings(
            candidates=list(out.candidates) + [native_hepatic],
        )
        hep_matches = [f for f in dedup["canonical_findings"] if f["finding_id"] == "abd_hep_z24_1"]
        self.assertEqual(len(hep_matches), 1)
        self.assertEqual(hep_matches[0]["max_3d_diameter_mm"], 40.0)
        self.assertEqual(hep_matches[0]["volume_cc"], 28.5)
        self.assertEqual(hep_matches[0]["mean_hu"], 42.0)
        self.assertIn("coarse_global_ml_decoder", hep_matches[0]["supporting_models"])

    def test_asl_trainer_dry_run_and_loss_suppression(self) -> None:
        # Logit -4.0 -> sigmoid ~0.018 < clip=0.05 -> shifted negative loss MUST equal 0.0
        asl_easy = compute_asymmetric_loss_pure_python([[-4.0, 2.0]], [[0.0, 1.0]], gamma_neg=4.0, gamma_pos=0.0, clip=0.05)
        self.assertEqual(asl_easy["mean_neg_loss"], 0.0)
        self.assertGreater(asl_easy["mean_pos_loss"], 0.0)

        # Logit 0.0 -> sigmoid 0.5 > clip=0.05 -> positive hard-negative loss
        asl_hard = compute_asymmetric_loss_pure_python([[0.0]], [[0.0]], gamma_neg=4.0, gamma_pos=0.0, clip=0.05)
        self.assertGreater(asl_hard["mean_neg_loss"], 0.0)

        smoke = run_dry_run_training_smoke(gamma_neg=4.0, gamma_pos=0.0, clip=0.05, steps=4, lr=0.08)
        self.assertEqual(smoke["status"], "OK")
        self.assertTrue(smoke["under_20mb_budget"])
        self.assertLess(smoke["model_size_mb"], 20.0)
        self.assertTrue(smoke["loss_decreased"])


if __name__ == "__main__":
    unittest.main()
