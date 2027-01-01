"""
Offline Pure-Python CPU Unit Tests for OmniRad SI v4.0 Sprint 4 (`tests/test_v40_sprint4.py`).

Validates:
  1. Default calibration artifact (`config/calibration/v4_default.json`) emits explicit
     `status="UNCALIBRATED", calibration_sample_n=0` with zero fabricated probabilities
  2. Offline `fit_calibration_artifact` supports `isotonic` (PAVA), `platt`, and `temperature`
     and round-trips through `CalibrationAdapter` with Wilson 95% intervals
  3. Evidence Gate (`pipeline/evidence_gate.py`) quarantines ungrounded VLM claims and
     `LIKELY_ARTIFACT`-linked claims by default, drops them under `strict_mode=True`, and
     never over-quarantines verified negative statements or `UNABLE_TO_ASSESS` disclosures
  4. Retired pseudo-probabilistic consensus labels (`FULL_3_MODEL_CONSENSUS`,
     `PARTIAL_2_MODEL_CONSENSUS`, `HIGH_CONFIDENCE_MULTI_MODEL`) never appear in rendered HTML;
     `UNABLE_TO_ASSESS`, `CONTRAST_PHASE_INCOMPATIBLE` wording, clickable gallery provenance
     anchors, and visually separated `quarantine-box` render cleanly
  5. External `enforce_numeric_guard()` catches hallucinated metrics even after the Evidence Gate
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.calibration import (
    CalibrationAdapter,
    fit_calibration_artifact,
    format_calibrated_confidence_label,
)
from pipeline.evidence_gate import build_evidence_registry, enforce_evidence_gate
from pipeline.input_gate import derive_input_gate_unable_flags, validate_study_input
from pipeline.numeric_guard import enforce_numeric_guard
from pipeline.report_drafter import validate_structured_report_dict
from pipeline.report_exporter import build_draft_report_html
from pipeline.schemas import CandidateFinding, UnableToAssessFlag


class TestV40Sprint4CalibrationAndEvidence(unittest.TestCase):
    def test_default_calibration_is_explicitly_uncalibrated_zero_fabrication(self) -> None:
        adapter = CalibrationAdapter.from_json_path()
        self.assertEqual(adapter.artifact_id, "v4_default_uncalibrated")
        self.assertEqual(adapter.status, "UNCALIBRATED")
        self.assertEqual(adapter.calibration_sample_n, 0)

        cal = adapter.calibrate("monai_lung_nodule_ct_detection", "pulmonary_nodule", raw_score=0.73)
        self.assertEqual(cal.status, "UNCALIBRATED")
        self.assertEqual(cal.calibration_sample_n, 0)
        self.assertIsNone(cal.calibrated_probability)
        self.assertEqual(cal.raw_score, 0.73)
        self.assertIn("UNCALIBRATED", format_calibrated_confidence_label(cal))

        det_cal = adapter.calibrate("det_hu_calcification", "calculus", raw_score=None, is_deterministic_rule=True)
        self.assertEqual(det_cal.status, "DETERMINISTIC_RULE")
        self.assertIsNone(det_cal.calibrated_probability)

    def test_platt_temperature_isotonic_and_offline_fitter(self) -> None:
        records = [
            {"detector_name": "monai_lung_nodule", "finding_category": "nodule", "raw_score": 0.08, "label": 0},
            {"detector_name": "monai_lung_nodule", "finding_category": "nodule", "raw_score": 0.15, "label": 0},
            {"detector_name": "monai_lung_nodule", "finding_category": "nodule", "raw_score": 0.25, "label": 0},
            {"detector_name": "monai_lung_nodule", "finding_category": "nodule", "raw_score": 0.40, "label": 0},
            {"detector_name": "monai_lung_nodule", "finding_category": "nodule", "raw_score": 0.55, "label": 1},
            {"detector_name": "monai_lung_nodule", "finding_category": "nodule", "raw_score": 0.70, "label": 1},
            {"detector_name": "monai_lung_nodule", "finding_category": "nodule", "raw_score": 0.85, "label": 1},
            {"detector_name": "monai_lung_nodule", "finding_category": "nodule", "raw_score": 0.94, "label": 1},
        ]
        with tempfile.TemporaryDirectory() as tmp:
            for method in ("isotonic", "platt", "temperature"):
                art_path = Path(tmp) / f"cal_{method}.json"
                art = fit_calibration_artifact(
                    records=records,
                    method=method,
                    artifact_id=f"cohort_{method}",
                    min_samples=5,
                    min_positives=4,
                    k_folds=4,
                    output_path=art_path,
                )
                self.assertEqual(art["status"], "CALIBRATED")
                self.assertEqual(art["calibration_sample_n"], 8)
                adapter = CalibrationAdapter.from_json_path(art_path)
                p_low = adapter.calibrate("monai_lung_nodule", "nodule", 0.12)
                p_high = adapter.calibrate("monai_lung_nodule", "nodule", 0.90)
                self.assertEqual(p_low.status, "CALIBRATED")
                self.assertEqual(p_high.status, "CALIBRATED")
                self.assertEqual(p_low.calibration_sample_n, 8)
                self.assertIsNotNone(p_low.calibrated_probability)
                self.assertIsNotNone(p_high.calibrated_probability)
                self.assertLess(p_low.calibrated_probability, p_high.calibrated_probability)
                self.assertIsNotNone(p_high.uncertainty_band)
                self.assertLessEqual(p_high.uncertainty_band[0], p_high.uncertainty_band[1])

    def test_evidence_gate_quarantine_vs_strict_and_artifact_filtering(self) -> None:
        cands = [
            CandidateFinding(
                finding_id="hep_01",
                region="abdomen",
                series_uid="SE1",
                source_detector="det_hu_hepatic_mass",
                finding_type="focal_hepatic_mass",
                anatomical_location="right hepatic lobe",
                peak_z_coarse=24,
                max_3d_diameter_mm=40.0,
                volume_cc=28.5,
                mean_hu=42.0,
                raw_score=0.88,
            ),
            CandidateFinding(
                finding_id="nod_art_01",
                region="thorax_breast_axilla",
                series_uid="SE1",
                source_detector="monai_lung_nodule_ct_detection",
                finding_type="pulmonary_nodule",
                anatomical_location="left lower lobe",
                peak_z_coarse=52,
                max_3d_diameter_mm=6.2,
                volume_cc=0.14,
                mean_hu=35.0,
                raw_score=0.61,
            ),
        ]
        ver_payload = {
            "verifications_by_id": {
                "hep_01": {"verifier_status": "VERIFIED_FINDING", "clinical_description": "Focal hypodense right hepatic lobe mass."},
                "nod_art_01": {"verifier_status": "LIKELY_ARTIFACT", "artifact_subtype": "pulmonary_vessel", "clinical_description": "Normal vessel."},
            }
        }
        registry = build_evidence_registry(
            series_uid="SE1",
            v4_candidates=cands,
            v4_verifications=ver_payload,
            organ_panel={"organs": {"liver": {"volume_cc": 1450.0, "max_3d_diameter_mm": 205.0, "mean_hu": 84.0, "bbox": [10, 40, 10, 40, 10, 35]}}},
        )

        raw_report = {
            "technique": "3D CT abdomen/thorax",
            "clinical_indication": "Oncology staging",
            "findings": (
                "Verified focal hepatic mass [#hep_01] measuring 40.0 mm in right hepatic lobe. "
                "No acute pleural effusion identified. "
                "Unable to assess axillary lymph nodes due to missing detector weights. "
                "Suspicious pulmonary nodule [#nod_art_01] in left lower lobe. "
                "Spiculated 18.0 mm right breast mass with necrotic axillary node."
            ),
            "findings_by_system": {
                "liver_and_biliary": "Liver (volume 1450.0 cc, mean 84.0 HU). Focal hepatic mass [#hep_01] (40.0 mm).",
                "fluid_and_peritoneum_or_pleura": "No acute pleural effusion identified.",
            },
            "pathology_findings": [
                {"finding_id": "hep_01", "finding_name": "focal hepatic mass", "verifier_status": "VERIFIED_FINDING", "volume_cc": 28.5, "max_3d_diameter_mm": 40.0, "mean_hu": 42.0},
                {"finding_id": "nod_art_01", "finding_name": "pulmonary nodule", "verifier_status": "LIKELY_ARTIFACT", "volume_cc": 0.14, "max_3d_diameter_mm": 6.2, "mean_hu": 35.0},
            ],
            "impression": [
                "1. Verified finding [#hep_01]: focal hepatic mass (40.0 mm, 28.5 cc, 42.0 HU).",
                "2. Spiculated 18.0 mm right breast mass with necrotic axillary node.",
            ],
            "uncertainty_and_limitations": "AI decision-support draft awaiting qualified radiologist sign-off.",
        }

        # Default mode: QUARANTINE
        gated_q, res_q = enforce_evidence_gate(raw_report, registry, strict_mode=False)
        self.assertFalse(res_q.passed)
        self.assertEqual(res_q.dropped_count, 0)
        self.assertGreaterEqual(res_q.quarantined_count, 3)  # nod_art_01 prose + breast prose + imp breast + pf nod_art_01
        self.assertIn("focal hepatic mass [#hep_01]", gated_q["findings"])
        self.assertIn("No acute pleural effusion identified.", gated_q["findings"])
        self.assertIn("Unable to assess axillary lymph nodes", gated_q["findings"])
        self.assertNotIn("right breast mass", gated_q["findings"])
        self.assertNotIn("nod_art_01", gated_q["findings"])
        self.assertEqual(len(gated_q["pathology_findings"]), 1)
        self.assertEqual(gated_q["pathology_findings"][0]["finding_id"], "hep_01")
        self.assertTrue(any("right breast mass" in n["text"] for n in gated_q["unverified_vlm_notes"]))
        self.assertTrue(any("LIKELY_ARTIFACT" in (n["quarantine_reason"] or "") for n in gated_q["unverified_vlm_notes"]))

        # Strict mode: DROP completely
        gated_s, res_s = enforce_evidence_gate(raw_report, registry, strict_mode=True)
        self.assertFalse(res_s.passed)
        self.assertEqual(gated_s["unverified_vlm_notes"], [])
        self.assertEqual(res_s.quarantined_count, 0)
        # Strict mode drops every violation (4 raw occurrences; quarantine mode deduplicated the repeated breast sentence into 3 unique notes)
        self.assertEqual(res_s.dropped_count, len(res_q.violation_reasons))
        self.assertGreaterEqual(res_s.dropped_count, res_q.quarantined_count)
        self.assertNotIn("right breast mass", gated_s["findings"])
        self.assertIn("No acute pleural effusion identified.", gated_s["findings"])

    def test_retired_pseudo_probabilistic_labels_and_html_provenance_anchors(self) -> None:
        meta_nc = {
            "Modality": "CT",
            "BodyPartExamined": "CHEST ABDOMEN PELVIS",
            "SeriesDescription": "CAP Non-Contrast Plain",
            "ImageType": "ORIGINAL\\PRIMARY\\AXIAL",
            "SliceThickness": 2.0,
            "ContrastBolusAgent": "",
            "slice_count": 80,
        }
        ood = validate_study_input("cap", meta_nc)
        uta_flags = derive_input_gate_unable_flags(ood, "cap", spacing_mm=(0.8, 0.8, 2.0))
        uta_flags.append(
            UnableToAssessFlag(
                region="thorax_breast_axilla",
                reason_code="UNSEGMENTED_ANATOMY",
                detail="Axillary lymph node detector unavailable.",
                affected_findings=("axillary_lymph_nodes",),
            )
        )

        # Even if legacy strings are supplied inside consensus/pathology dicts, HTML must sanitize them
        c_hep = CandidateFinding(
            finding_id="hep_01",
            region="abdomen",
            series_uid="SE1",
            source_detector="det_hu_hepatic_mass",
            finding_type="focal_hepatic_mass",
            anatomical_location="right hepatic lobe",
            peak_z_coarse=24,
            max_3d_diameter_mm=40.0,
            volume_cc=28.5,
            mean_hu=42.0,
            raw_score=0.88,
        )
        registry = build_evidence_registry(
            series_uid="SE1",
            v4_candidates=[c_hep],
            v4_verifications={"verifications_by_id": {"hep_01": {"verifier_status": "VERIFIED_FINDING"}}},
        )
        rep = validate_structured_report_dict(
            {
                "technique": "3D Non-Contrast CAP CT",
                "clinical_indication": "Oncology surveillance",
                "findings": "Focal hepatic mass [#hep_01] measuring 40.0 mm. Unverified 12.0 mm axillary node noted.",
                "pathology_findings": [
                    {
                        "finding_id": "hep_01",
                        "finding_name": "focal hepatic mass",
                        "anatomical_location": "right hepatic lobe",
                        "volume_cc": 28.5,
                        "max_3d_diameter_mm": 40.0,
                        "mean_hu": 42.0,
                        "slice_index": 24,
                        "consensus_tier": "HIGH_CONFIDENCE_MULTI_MODEL",
                        "verifier_status": "VERIFIED_FINDING",
                        "calibrated_confidence": {"status": "UNCALIBRATED", "raw_score": 0.88, "calibration_sample_n": 0},
                    }
                ],
                "impression": ["1. Verified finding [#hep_01]: focal hepatic mass (40.0 mm, 28.5 cc, 42.0 HU)."],
                "uncertainty_and_limitations": "Draft awaiting radiologist review.",
                "unable_to_assess": [u.to_dict() for u in uta_flags],
            }
        ).to_dict()
        gated, _ = enforce_evidence_gate(rep, registry, strict_mode=False)

        with tempfile.TemporaryDirectory() as tmp:
            from PIL import Image

            fake_png = Path(tmp) / "hep.png"
            Image.new("RGB", (64, 64), (10, 20, 30)).save(fake_png)
            html_out = build_draft_report_html(
                report=gated,
                measurements_payload={
                    "study_metadata": {"modality": "CT", "detected_contrast_phase": "non_contrast"},
                    "measurement": {"model_name": "TotalSegmentator", "prompt": "liver", "detected": True, "volume_cc": 1450.0, "max_diameter_mm": 205.0},
                },
                consensus={"inter_model_agreement": {"overall_agreement_state": "FULL_3_MODEL_CONSENSUS", "spatial_dice_pct": 94.0}},
                audit_log={"numeric_guard_status": "PASSED", "timestamp_utc": "2026-12-26T17:00:00Z"},
                finding_gallery=[{"finding_id": "hep_01", "finding_name": "focal hepatic mass", "peak_z": 24, "png_path": str(fake_png), "caption": "Focal hepatic mass"}],
            )

            self.assertNotIn("FULL_3_MODEL_CONSENSUS", html_out)
            self.assertNotIn("PARTIAL_2_MODEL_CONSENSUS", html_out)
            self.assertNotIn("HIGH_CONFIDENCE_MULTI_MODEL", html_out)
            self.assertIn("Coverage &amp; Assessment Limitations (UNABLE_TO_ASSESS)", html_out)
            self.assertIn("solid-organ parenchymal enhancement and vascular/nodal differentiation", html_out)
            self.assertIn("id='finding-card-hep_01'", html_out)
            self.assertIn("href='#finding-card-hep_01'", html_out)
            self.assertIn("VERIFIED_FINDING", html_out)
            self.assertIn("UNCALIBRATED", html_out)
            self.assertIn("quarantine-box", html_out)
            self.assertIn("Quarantined Unverified VLM Notes", html_out)

    def test_external_numeric_guard_runs_after_evidence_gate(self) -> None:
        c_hep = CandidateFinding(
            finding_id="hep_01",
            region="abdomen",
            series_uid="SE1",
            source_detector="det_hu_hepatic_mass",
            finding_type="focal_hepatic_mass",
            anatomical_location="right hepatic lobe",
            peak_z_coarse=24,
            max_3d_diameter_mm=40.0,
            volume_cc=28.5,
            mean_hu=42.0,
            raw_score=0.88,
        )
        registry = build_evidence_registry(
            series_uid="SE1",
            v4_candidates=[c_hep],
            v4_verifications={"verifications_by_id": {"hep_01": {"verifier_status": "VERIFIED_FINDING"}}},
        )
        # Passes Evidence Gate via explicit [#hep_01], but contains hallucinated measurement 999.9 mm
        rep = {
            "findings": "Focal hepatic mass [#hep_01] measuring 999.9 mm in right hepatic lobe.",
            "impression": ["1. Verified finding [#hep_01]: focal hepatic mass (999.9 mm)."],
            "unable_to_assess": [{"region": "abdomen", "reason_code": "CONTRAST_PHASE_INCOMPATIBLE", "detail": "Non-contrast."}],
        }
        gated, ev_res = enforce_evidence_gate(rep, registry, strict_mode=False)
        self.assertTrue(ev_res.passed)

        guarded, ng_res = enforce_numeric_guard(
            report_dict=gated,
            structured_metrics={"primary_organ": {"prompt": "liver", "volume_cc": 1450.0, "max_diameter_mm": 205.0}},
            module="abdomen",
            tolerance=0.2,
        )
        self.assertFalse(ng_res["numeric_guard_passed"])
        self.assertEqual(ng_res["enforcement_action"], "REPLACED_WITH_DETERMINISTIC_PROSE")
        self.assertNotIn("999.9", guarded["findings"])
        # Limitations and evidence metadata remain intact after deterministic replacement
        self.assertEqual(len(guarded["unable_to_assess"]), 1)
        self.assertIn("evidence_gate", guarded)


if __name__ == "__main__":
    unittest.main()
