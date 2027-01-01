"""
Offline Unit Tests for Multi-Model 3D CT Radiologist Co-Pilot (v2.0).

Designed to execute cleanly on CPU hosts (including local Windows Python 3.12 with
stdlib + pydantic + Pillow) without requiring GPU/PyTorch/MONAI/pydicom, while
verifying real artifacts from `data/outputs/liver_0_liver_20261126_174857` read-only.
"""

from __future__ import annotations

import html
import json
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from agents.merlin_screener import MerlinVolumeScreener
from pipeline.adapters.vista3d_adapter import Vista3DAdapter
from pipeline.dicom_ingest import (
    PHI_TAGS_TO_STRIP,
    convert_pixels_to_hu,
    strip_phi_from_metadata_dict,
    validate_ct_series_geometry,
)
from pipeline.nnunet_baseline import resolve_monai_wholebody_labels
from pipeline.report_drafter import (
    _extract_json_object,
    _strip_medgemma_thought_and_specials,
    validate_structured_report_dict,
    verify_report_consistency,
)
from pipeline.report_exporter import LAB_SAFETY_BANNER, export_draft_reports
from scripts.run_batch_validation import aggregate_validation_metrics, discover_scan_cases
from ui.app import load_run_bundle


REAL_LIVER0_RUN_DIR = PROJECT_ROOT / "data" / "outputs" / "liver_0_liver_20261126_174857"


class TestReportDrafterV2(unittest.TestCase):
    def test_strip_medgemma_thought_blocks_and_bare_preamble(self) -> None:
        raw_tokens = '<unused94>thought\nReasoning here...<unused95>{"findings": "Normal"}'
        self.assertEqual(_strip_medgemma_thought_and_specials(raw_tokens), '{"findings": "Normal"}')

        raw_bare = (
            "thought\nThe user wants me to generate a structured CT report.\n"
            "**Plan:**\n1. Build JSON.\n```json\n{\"ok\": true}\n```"
        )
        stripped = _strip_medgemma_thought_and_specials(raw_bare)
        self.assertTrue(stripped.startswith("```json"))
        self.assertEqual(_extract_json_object(raw_bare), {"ok": True})

    def test_extract_json_object_never_raises_on_malformed_or_clipped_inputs(self) -> None:
        fallback = {"fallback_used": True}
        for bad in (None, "", "   ", "<unused94>thought\nIncomplete trace only", "not json {broken"):
            res = _extract_json_object(bad, fallback=fallback)
            self.assertEqual(res, fallback)

        fenced = "<unused94>thought\nPlan<unused95>\n```json\n{\"technique\": \"CT abdomen\", \"ok\": 1}\n```"
        self.assertEqual(_extract_json_object(fenced, fallback=fallback), {"technique": "CT abdomen", "ok": 1})

        clipped = '{"technique": "CT chest", "clinical_indication": "Nodules"'
        self.assertEqual(
            _extract_json_object(clipped, fallback=fallback),
            {"technique": "CT chest", "clinical_indication": "Nodules"},
        )

    def test_strict_v2_schema_and_critic_numerical_parity(self) -> None:
        payload = {
            "study_metadata": {"modality": "CT", "window_preset": "soft_tissue"},
            "technique": "CT abdomen in RAS orientation (soft_tissue window, spacing 0.703125 x 0.703125 x 5.0 mm).",
            "clinical_indication": "Abdominal CT evaluation for hepatic morphology, volume, and focal lesions.",
            "organ_measurements": {"liver": {"volume_cc": 1312.0601, "max_diameter_mm": 242.3639}},
            "pathology_findings": [
                {
                    "finding": "liver tumor",
                    "detected": True,
                    "confidence_pct": 94.5,
                    "source_model": "BiomedParse v2",
                    "lesion_volume_cc": 14.25,
                    "lesion_max_3d_diameter_mm": 32.4,
                    "details": "Focal hypoattenuating lesion measured at 14.25 cc (32.4 mm).",
                }
            ],
            "findings": (
                "BiomedParse v2 segmented the liver with volume 1312.0601 cc and max 3D diameter 242.3639 mm. "
                "Pathology pass segmented liver tumor measuring 14.25 cc and 32.4 mm."
            ),
            "impression": [
                "1. Consensus Findings: Liver confirmed across 3 models.",
                "2. Single-Model / Discordant Findings: Focal liver tumor (BiomedParse v2 94.5%).",
            ],
            "discordance_alerts": ["Focal lesion pass performed solely by BiomedParse v2."],
            "uncertainty_and_limitations": "Research prototype draft; no trained nnU-Net v2 checkpoint active.",
            "radiologist_signoff_required": False,  # Model validator enforces True
        }
        validated = validate_structured_report_dict(payload)
        self.assertTrue(validated.radiologist_signoff_required)
        self.assertEqual(validated.exam_and_technique, validated.technique)
        self.assertEqual(len(validated.pathology_findings), 1)

        organ_meas = {
            "prompt": "liver",
            "detected": True,
            "volume_cc": 1312.0601,
            "max_diameter_mm": 242.3639,
            "max_axial_diameter_mm": 230.1,
            "volume_mm3": 1312060.1,
            "spacing_mm": [0.703125, 0.703125, 5.0],
        }
        path_meas = {
            "prompt": "liver tumor",
            "detected": True,
            "volume_cc": 14.25,
            "max_diameter_mm": 32.4,
            "max_axial_diameter_mm": 29.0,
            "volume_mm3": 14250.0,
        }
        audit_ok = verify_report_consistency(
            report=validated,
            measurement=organ_meas,
            pathology_measurement=path_meas,
        )
        self.assertEqual(audit_ok.audit_status, "PASSED", msg=f"Unexpected discrepancies: {audit_ok.discrepancies}")

        # Zero-detection hallucination must trigger FLAGGED_DISCREPANCY
        zero_meas = {
            "prompt": "pancreas",
            "detected": False,
            "volume_cc": 0.0,
            "max_diameter_mm": 0.0,
        }
        hallucinated = validate_structured_report_dict(
            {
                "technique": "Abdominal CT soft_tissue window.",
                "clinical_indication": "Evaluate pancreas.",
                "findings": "Pancreas measured at 85.4 cc and 92.0 mm despite zero voxels.",
                "impression": ["Pancreatic lesion suspected."],
                "uncertainty_and_limitations": "Draft output for review only.",
            }
        )
        audit_fail = verify_report_consistency(report=hallucinated, measurement=zero_meas)
        self.assertEqual(audit_fail.audit_status, "FLAGGED_DISCREPANCY")


class TestMonaiWholeBodyLabelMap(unittest.TestCase):
    def test_12_plus_anatomical_organs_and_lesion_exclusion(self) -> None:
        expected = {
            "liver": [5],
            "spleen": [1],
            "right kidney": [2],
            "left kidney": [3],
            "kidneys": [2, 3],
            "gallbladder": [4],
            "stomach": [6],
            "aorta": [7],
            "ivc": [8],
            "portal vein": [9],
            "pancreas": [10],
            "adrenal glands": [11, 12],
            "lungs": [13, 14, 15, 16, 17],
            "left_lung": [13, 14],
            "right-lung": [15, 16, 17],
            "heart": [44, 45, 46, 47, 48],
            "spine": list(range(18, 42)),
            "urinary_bladder": [104],
        }
        self.assertGreaterEqual(len(expected), 15)
        for prompt, labels in expected.items():
            self.assertEqual(resolve_monai_wholebody_labels(prompt), labels, msg=f"Failed for prompt={prompt!r}")

        # Pathology/lesion prompts must return None so Model 2 is never falsely scored on whole organs
        self.assertIsNone(resolve_monai_wholebody_labels("liver tumor"))
        self.assertIsNone(resolve_monai_wholebody_labels("lung nodule"))


class TestDicomIngestValidation(unittest.TestCase):
    def test_hu_conversion_and_slope_validation(self) -> None:
        hu = convert_pixels_to_hu([0, 324, 1024, 1064, 2024], rescale_slope=1.0, rescale_intercept=-1024.0)
        self.assertEqual(hu, [-1024.0, -700.0, 0.0, 40.0, 1000.0])
        with self.assertRaises(ValueError):
            convert_pixels_to_hu([100], rescale_slope=0.0, rescale_intercept=0.0)

    def test_series_geometry_validation(self) -> None:
        geom = validate_ct_series_geometry(
            modalities=["CT", "CT", "CT", "CT"],
            series_uids=["1.2.3.4"] * 4,
            z_positions=[15.0, 0.0, 10.0, 5.0],
        )
        self.assertEqual(geom["sorted_indices"], [1, 3, 2, 0])
        self.assertEqual(geom["dz_mm"], 5.0)

        with self.assertRaises(ValueError):  # <3 slices
            validate_ct_series_geometry(["CT", "CT"], ["1.2"] * 2, [0.0, 5.0])
        with self.assertRaises(ValueError):  # non-CT modality
            validate_ct_series_geometry(["MR", "MR", "MR"], ["1.2"] * 3, [0.0, 5.0, 10.0])
        with self.assertRaises(ValueError):  # mixed SeriesInstanceUID
            validate_ct_series_geometry(["CT"] * 3, ["1.2.1", "1.2.1", "1.2.2"], [0.0, 5.0, 10.0])
        with self.assertRaises(ValueError):  # duplicate Z position
            validate_ct_series_geometry(["CT"] * 3, ["1.2"] * 3, [0.0, 0.0, 5.0])
        with self.assertRaises(ValueError):  # non-uniform slice spacing
            validate_ct_series_geometry(["CT"] * 3, ["1.2"] * 3, [0.0, 5.0, 15.0])

    def test_phi_stripping(self) -> None:
        self.assertIn("PatientName", PHI_TAGS_TO_STRIP)
        self.assertIn("PatientID", PHI_TAGS_TO_STRIP)
        raw_meta = {
            "modality": "CT",
            "PatientName": "Jane Doe",
            "patient_id": "MRN-998877",
            "InstitutionName": "Memorial Hospital",
            "ReferringPhysicianName": "Dr. Smith",
            "AccessionNumber": "ACC-123",
            "preprocessed_shape": [512, 512, 75],
        }
        cleaned = strip_phi_from_metadata_dict(raw_meta)
        self.assertEqual(cleaned["patient_id"], "ANONYMIZED")
        self.assertIsNone(cleaned["PatientName"])
        self.assertIsNone(cleaned["InstitutionName"])
        self.assertIsNone(cleaned["ReferringPhysicianName"])
        self.assertIsNone(cleaned["AccessionNumber"])
        self.assertEqual(cleaned["preprocessed_shape"], [512, 512, 75])


class TestReportExporterAndUIBundleOnRealLiver0(unittest.TestCase):
    @unittest.skipUnless(REAL_LIVER0_RUN_DIR.is_dir(), "Verified liver_0 baseline run not present")
    def test_exporter_and_ui_bundle_read_only_on_real_liver0(self) -> None:
        bundle = load_run_bundle(REAL_LIVER0_RUN_DIR)
        self.assertEqual(bundle.audit_status, "PASSED")
        self.assertAlmostEqual(float(bundle.measurement["volume_cc"]), 1312.0601, places=3)
        self.assertIsNotNone(bundle.key_slices_path)

        with tempfile.TemporaryDirectory() as tmpdir:
            exported = export_draft_reports(
                output_dir=tmpdir,
                report=bundle.report or {},
                measurements_payload=bundle.measurements_payload or {},
                consensus=bundle.consensus,
                audit_log=bundle.audit_log,
                key_slices_png=bundle.key_slices_path,
            )
            html_file = Path(exported.html_path)
            self.assertTrue(html_file.is_file())
            html_text = html_file.read_text(encoding="utf-8")
            self.assertIn(html.escape(LAB_SAFETY_BANNER), html_text)
            self.assertIn("data:image/png;base64,", html_text)
            self.assertIn("1312.0601", html_text)
            self.assertIn("SPATIAL_MASK_CONCORDANT", html_text)
            self.assertNotIn("FULL_3_MODEL_CONSENSUS", html_text)
            self.assertIn("Consultant Radiologist Verification", html_text)
            self.assertTrue(
                exported.pdf_status.startswith(("GENERATED_REPORTLAB", "GENERATED_WEASYPRINT", "SKIPPED_NO_PDF_ENGINE")),
                msg=f"Unexpected pdf_status: {exported.pdf_status}",
            )


class TestOptionalBackendsAndBatchSummary(unittest.TestCase):
    def test_merlin_and_vista3d_graceful_guards(self) -> None:
        screener = MerlinVolumeScreener()
        if not screener.is_installed():
            res = screener.screen_volume(nifti_path="nonexistent_scan.nii.gz")
            self.assertTrue(res.enabled)
            self.assertEqual(res.status, "SKIPPED_NOT_INSTALLED")

        adapter = Vista3DAdapter()
        hw = adapter.check_hardware_readiness(min_vram_gb=24.0)
        if not hw["ready"]:
            with self.assertRaises(RuntimeError):
                adapter.load_model()

    def test_batch_validation_discovery_and_aggregation(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            (root / "case_a.nii.gz").write_bytes(b"")
            (root / "case_b.nii").write_bytes(b"")
            dicom_sub = root / "dicom_case_c"
            dicom_sub.mkdir()
            (dicom_sub / "slice001.dcm").write_bytes(b"")

            discovered = discover_scan_cases(root)
            self.assertEqual([p.name for p in discovered], ["case_a.nii.gz", "case_b.nii", "dicom_case_c"])

        summary = aggregate_validation_metrics(
            [
                {
                    "case_id": "liver_0",
                    "status": "COMPLETED",
                    "dice_score": 0.96,
                    "hd95_mm": 4.0,
                    "volume_error_pct": 2.5,
                    "consensus_state": "FULL_3_MODEL_CONSENSUS",
                    "pass_b_json_success": True,
                    "peak_vram_mb": 4200.0,
                    "runtime_sec": 120.0,
                },
                {
                    "case_id": "liver_1",
                    "status": "COMPLETED",
                    "dice_score": 0.94,
                    "hd95_mm": 6.0,
                    "volume_error_pct": 3.5,
                    "consensus_state": "PARTIAL_2_MODEL_CONSENSUS",
                    "pass_b_json_success": False,
                    "peak_vram_mb": 4600.0,
                    "runtime_sec": 140.0,
                },
                {"case_id": "bad_scan", "status": "FAILED"},
            ]
        )
        self.assertEqual(summary["total_cases"], 3)
        self.assertEqual(summary["completed_cases"], 2)
        self.assertEqual(summary["failed_cases"], 1)
        self.assertEqual(summary["mean_dice"], 0.95)
        self.assertEqual(summary["mean_hd95_mm"], 5.0)
        self.assertEqual(summary["consensus_rate"], 1.0)
        self.assertEqual(summary["pass_b_json_success_rate"], 0.5)
        self.assertEqual(summary["peak_vram_mb"], 4600.0)


if __name__ == "__main__":
    unittest.main()
