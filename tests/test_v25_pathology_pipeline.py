"""
Offline Unit Tests for Multi-Model 3D CT Radiologist Co-Pilot (v2.5).

Verifies all v2.5 pathology screening, MedGemma 1.5 multi-window RGB encoding,
quantitative multi-organ HU biomarkers & false-positive gates, NIfTI UTF-8 decoding,
RSNA non-repetitive report Critic verification, and HTML/PDF report exporting without
requiring a GPU runtime or modifying `data/outputs/liver_0_liver_20261126_174857`.
"""

from __future__ import annotations

import html
import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.consensus_engine import reconcile_three_model_consensus
from pipeline.hu_biomarkers import (
    evaluate_pathology_plausibility,
    extract_multi_organ_biomarker_panel,
)
from pipeline.ingest_preprocess import decode_nifti_header_text
from pipeline.report_drafter import (
    _extract_json_object,
    is_repetitive_uncertainty,
    validate_structured_report_dict,
    verify_report_consistency,
)
from pipeline.report_exporter import LAB_SAFETY_BANNER, export_draft_reports
from pipeline.segment_measure import get_region_pathology_prompts, slugify_prompt
from pipeline.visualize import compute_equidistant_z_indices, encode_ct_slice_medgemma_rgb


def _make_grid_3d(nx: int, ny: int, nz: int, fill: float) -> list:
    return [[[fill for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]


class TestMedGemma3DMultiWindowRGB(unittest.TestCase):
    def test_encode_ct_slice_medgemma_rgb_channels(self) -> None:
        # Matrix of key CT HU calibration points:
        #   -1024 HU -> R=0,   G=0,   B=0
        #      40 HU -> R~132, G~127, B~128
        #     215 HU -> R~154, G=255, B=255
        #    1024 HU -> R=255, G=255, B=255
        hu_2d = [
            [-1024.0, -135.0, 0.0],
            [40.0, 80.0, 215.0],
            [1024.0, -2000.0, 2000.0],
        ]
        rgb = encode_ct_slice_medgemma_rgb(hu_2d)

        # -1024 HU -> all 0
        self.assertEqual(list(rgb[0][0]), [0, 0, 0])
        # 0 HU -> R=128, G=98 (135/350*255=98.36), B=0
        self.assertEqual(int(rgb[0][2][0]), 128)
        self.assertEqual(int(rgb[0][2][1]), 98)
        self.assertEqual(int(rgb[0][2][2]), 0)
        # 40 HU -> G=128 (175/350*255=127.5 -> 128), B=128 (40/80*255=127.5 -> 128)
        self.assertEqual(int(rgb[1][0][1]), 128)
        self.assertEqual(int(rgb[1][0][2]), 128)
        # 80 HU -> B=255
        self.assertEqual(int(rgb[1][1][2]), 255)
        # 215 HU -> G=255, B=255
        self.assertEqual(int(rgb[1][2][1]), 255)
        self.assertEqual(int(rgb[1][2][2]), 255)
        # 1024 HU and clipping -> [255, 255, 255]
        self.assertEqual(list(rgb[2][0]), [255, 255, 255])
        self.assertEqual(list(rgb[2][1]), [0, 0, 0])
        self.assertEqual(list(rgb[2][2]), [255, 255, 255])

    def test_equidistant_z_indices_superior_to_inferior(self) -> None:
        z_list = compute_equidistant_z_indices(nz=75, max_slices=24)
        self.assertEqual(len(z_list), 24)
        self.assertEqual(z_list[0], 74)   # superior top
        self.assertEqual(z_list[-1], 0)   # inferior bottom
        self.assertEqual(z_list, sorted(z_list, reverse=True))


class TestHUBiomarkersAndPlausibilityGate(unittest.TestCase):
    def test_steatosis_hepatomegaly_and_calculus_flags(self) -> None:
        # Construct 6x6x6 volume at 10x10x10 mm (1 cc per voxel)
        # Liver (id=1): 25 HU (< 40 HU steatosis)
        # Spleen (id=2): 50 HU (spleen - liver = 25 > 10 HU)
        # Gallbladder (id=6): 4 voxels at 250 HU (> 180 HU calculus screen)
        vol_hu = _make_grid_3d(6, 6, 6, 30.0)
        org_map = _make_grid_3d(6, 6, 6, 0)

        for x in range(0, 3):
            for y in range(0, 3):
                for z in range(0, 3):
                    org_map[x][y][z] = 1  # liver: 27 voxels
                    vol_hu[x][y][z] = 25.0

        for x in range(3, 5):
            for y in range(0, 2):
                for z in range(0, 2):
                    org_map[x][y][z] = 2  # spleen: 8 voxels
                    vol_hu[x][y][z] = 50.0

        for z in range(2, 6):
            org_map[5][5][z] = 6  # gallbladder: 4 voxels
            vol_hu[5][5][z] = 250.0

        # Non-contrast aorta (id=8, 45 HU) confirming plain-phase acquisition
        for z in range(0, 3):
            org_map[0][5][z] = 8
            vol_hu[0][5][z] = 45.0

        panel = extract_multi_organ_biomarker_panel(
            volume_hu=vol_hu,
            organ_label_map=org_map,
            spacing_mm=(10.0, 10.0, 10.0),
            series_description="Abdomen Plain Non-Contrast",
        )
        self.assertEqual(panel["status"], "COMPLETED")
        self.assertEqual(panel["detected_contrast_phase"], "non_contrast (plain)")
        self.assertAlmostEqual(panel["organs"]["liver"]["mean_hu"], 25.0, places=2)
        self.assertAlmostEqual(panel["organs"]["spleen"]["mean_hu"], 50.0, places=2)
        flag_types = {f["flag_type"] for f in panel["diffuse_disease_flags"]}
        self.assertIn("HEPATIC_STEATOSIS_SCREEN", flag_types)
        self.assertIn("HIGH_ATTENUATION_FOCI_SCREEN", flag_types)

        # Companion V2 contrast-phase suppression check: portal-venous aorta (135 HU)
        vol_hu_pv = [[[v for v in row] for row in plane] for plane in vol_hu]
        for z in range(0, 3):
            vol_hu_pv[0][5][z] = 135.0
        pv_panel = extract_multi_organ_biomarker_panel(
            volume_hu=vol_hu_pv,
            organ_label_map=org_map,
            spacing_mm=(10.0, 10.0, 10.0),
            series_description="Abdomen Portal Venous",
        )
        pv_flag_types = {f["flag_type"] for f in pv_panel["diffuse_disease_flags"]}
        self.assertNotIn("HIGH_ATTENUATION_FOCI_SCREEN", pv_flag_types)

    def test_pathology_hu_plausibility_confirms_real_and_rejects_false_positives(self) -> None:
        spacing = (10.0, 10.0, 10.0)  # 1 voxel = 1.0 cc
        vol_hu = _make_grid_3d(4, 4, 4, 45.0)
        org_map = _make_grid_3d(4, 4, 4, 1)  # liver
        mask = _make_grid_3d(4, 4, 4, 0)

        for z in range(2):
            mask[1][1][z] = 1  # 2 voxels = 2.0 cc inside liver

        # Case A: Fluid/cyst mask placed on bone (+400 HU) -> REJECTED_LOW_PLAUSIBILITY
        vol_hu[1][1][0] = 400.0
        vol_hu[1][1][1] = 420.0
        bad_fluid = evaluate_pathology_plausibility(
            prompt="hepatic cyst",
            volume_hu=vol_hu,
            binary_mask=mask,
            spacing_mm=spacing,
            mean_probability_pct=82.0,
            organ_label_map=org_map,
        )
        self.assertFalse(bad_fluid["plausible"])
        self.assertEqual(bad_fluid["status"], "REJECTED_LOW_PLAUSIBILITY")
        self.assertTrue(any("density" in r.lower() for r in bad_fluid["rejection_reasons"]))

        # Case B: Fluid mask over +12 HU cyst -> CONFIRMED_PLAUSIBLE + localized in liver
        vol_hu[1][1][0] = 10.0
        vol_hu[1][1][1] = 14.0
        good_fluid = evaluate_pathology_plausibility(
            prompt="hepatic cyst",
            volume_hu=vol_hu,
            binary_mask=mask,
            spacing_mm=spacing,
            mean_probability_pct=82.0,
            organ_label_map=org_map,
        )
        self.assertTrue(good_fluid["plausible"])
        self.assertEqual(good_fluid["status"], "CONFIRMED_PLAUSIBLE")
        self.assertEqual(good_fluid["mean_hu"], 12.0)
        self.assertIn("liver", good_fluid["anatomical_location"].lower())


class TestNiftiDecodingAndPromptPanels(unittest.TestCase):
    def test_decode_nifti_header_text_handles_bytes_and_npbytes_repr(self) -> None:
        class _FakeNpBytes:
            def tobytes(self) -> bytes:
                return b"5.0.10\x00\x00"

        self.assertEqual(decode_nifti_header_text(b"5.0.10\x00"), "5.0.10")
        self.assertEqual(decode_nifti_header_text("np.bytes_(b'5.0.10')"), "5.0.10")
        self.assertEqual(decode_nifti_header_text(_FakeNpBytes()), "5.0.10")
        self.assertIsNone(decode_nifti_header_text(b"\x00\x00  "))
        self.assertIsNone(decode_nifti_header_text(None))

    def test_region_pathology_prompts_and_slug(self) -> None:
        prompts = get_region_pathology_prompts("abdomen", explicit_pathology_prompt="liver tumor, portal thrombus", auto_sweep=True)
        self.assertEqual(prompts[0], "liver tumor")
        self.assertIn("portal thrombus", prompts)
        self.assertIn("ascites", prompts)
        self.assertEqual(slugify_prompt("liver tumor"), "liver_tumor")


class TestRSNAReportCriticAndConsensus(unittest.TestCase):
    def test_critic_rejects_repetitive_uncertainty_and_validates_rsna_sections(self) -> None:
        findings_txt = (
            "The liver measures 1312.0601 cc with max 3D diameter 242.3639 mm. "
            "Focal hepatic cyst measures 14.25 cc (max 3D diameter 32.4 mm, mean 12.0 HU) within liver."
        )
        self.assertTrue(is_repetitive_uncertainty(findings_txt, findings_txt))
        self.assertFalse(
            is_repetitive_uncertainty(
                findings_txt,
                "Technical limits: 5.0 mm slice thickness; IV contrast phase unknown from NIfTI header.",
            )
        )

        organ_meas = {
            "prompt": "liver",
            "detected": True,
            "volume_cc": 1312.0601,
            "max_diameter_mm": 242.3639,
            "max_axial_diameter_mm": 230.0,
            "volume_mm3": 1312060.1,
            "spacing_mm": [0.703125, 0.703125, 5.0],
        }
        sweep = [
            {
                "finding_name": "hepatic cyst",
                "prompt": "hepatic cyst",
                "volume_cc": 14.25,
                "max_3d_diameter_mm": 32.4,
                "mean_hu": 12.0,
                "anatomical_location": "within liver",
            }
        ]

        repetitive_report = validate_structured_report_dict(
            {
                "technique": "Abdominal CT RAS 5.0 mm slices.",
                "clinical_indication": "Evaluate liver and lesions.",
                "findings": findings_txt,
                "pathology_findings": sweep,
                "impression": ["1. Hepatic cyst in liver.", "2. Normal hepatic volume."],
                "uncertainty_and_limitations": findings_txt,
            }
        )
        audit_rep = verify_report_consistency(
            repetitive_report,
            organ_meas,
            pathology_findings_sweep=sweep,
        )
        self.assertEqual(audit_rep.audit_status, "FLAGGED_DISCREPANCY")

        clean_report = validate_structured_report_dict(
            {
                "technique": "Abdominal CT RAS 5.0 mm slices.",
                "clinical_indication": "Evaluate liver and lesions.",
                "findings_by_system": {
                    "liver_and_biliary": "Liver 1312.0601 cc; 14.25 cc hepatic cyst.",
                    "spleen_and_pancreas": "Unremarkable spleen and pancreas.",
                },
                "findings": findings_txt,
                "pathology_findings": sweep,
                "impression": ["1. Focal hepatic cyst.", "2. Normal liver parenchyma."],
                "uncertainty_and_limitations": "Technical limits: 5.0 mm slice thickness; contrast phase not encoded in NIfTI header.",
            }
        )
        audit_ok = verify_report_consistency(
            clean_report,
            organ_meas,
            pathology_findings_sweep=sweep,
        )
        self.assertEqual(audit_ok.audit_status, "PASSED", msg=f"Discrepancies: {audit_ok.discrepancies}")

    def test_consensus_pathology_tiers_and_exporter_html_pdf(self) -> None:
        cons = reconcile_three_model_consensus(
            prompt="liver",
            primary_measurement={"prompt": "liver", "detected": True, "mean_probability_pct": 98.0, "volume_cc": 1312.0601, "max_diameter_mm": 242.3639},
            model2_result={"status": "COMPLETED_MONAI_BUNDLE", "model_name": "MONAI SegResNet", "measurement": {"detected": True, "mean_probability_pct": 96.0, "volume_cc": 1306.6095, "max_diameter_mm": 241.4289}},
            medgemma_blinded={
                "target_visually_present": True,
                "token_probability_pct": 85.0,
                "visual_summary": "Hepatic cyst seen in right lobe.",
                "screening_checklist": {
                    "cystic_or_hypodense_lesions": {"detected": True, "organ_or_location": "liver", "description": "hepatic cyst"},
                },
            },
            precomputed_spatial_dice_pct=97.15,
            pathology_findings_sweep=[
                {
                    "prompt": "hepatic cyst",
                    "anatomical_location": "within liver (100.0% voxel overlap)",
                    "volume_cc": 14.25,
                    "max_3d_diameter_mm": 32.4,
                    "mean_hu": 12.0,
                    "slice_index": 58,
                    "mean_probability_pct": 88.0,
                }
            ],
        )
        self.assertEqual(cons.pathology_finding_consensus[0].consensus_tier, "VERIFIED_FINDING")
        self.assertEqual(cons.pathology_finding_consensus[0].verifier_status, "VERIFIED_FINDING")
        self.assertEqual(cons.pathology_finding_consensus[0].calibrated_confidence["status"], "UNCALIBRATED")

        rep_dict = {
            "technique": "Abdominal CT soft_tissue window.",
            "clinical_indication": "Evaluate liver.",
            "findings_by_system": {"liver_and_biliary": "Liver 1312.0601 cc with 14.25 cc hepatic cyst."},
            "findings": "Liver 1312.0601 cc; hepatic cyst 14.25 cc (32.4 mm, mean 12.0 HU).",
            "pathology_findings": cons.to_dict()["pathology_finding_consensus"],
            "impression": ["1. Hepatic cyst in liver."],
            "uncertainty_and_limitations": "5.0 mm slice thickness; Draft for Radiologist Review Only.",
            "radiologist_signoff_required": True,
        }
        meas_payload = {
            "study_metadata": {"modality": "CT", "preprocessed_shape": [512, 512, 75], "preprocessed_spacing_mm": [0.703, 0.703, 5.0]},
            "measurement": {"prompt": "liver", "detected": True, "mean_probability_pct": 98.0, "volume_cc": 1312.0601, "max_diameter_mm": 242.3639},
        }
        org_panel = {
            "status": "COMPLETED",
            "organs": {"liver": {"volume_cc": 1312.0, "max_3d_diameter_mm": 242.0, "mean_hu": 55.0, "median_hu": 56.0, "iqr_hu": 12.0}},
            "diffuse_disease_flags": [],
        }

        with tempfile.TemporaryDirectory() as tmpdir:
            exported = export_draft_reports(
                output_dir=tmpdir,
                report=rep_dict,
                measurements_payload=meas_payload,
                consensus=cons.to_dict(),
                audit_log={"audit_status": "PASSED", "timestamp_utc": "2026-12-05T00:00:00Z"},
                organ_panel=org_panel,
                pathology_findings=cons.to_dict()["pathology_finding_consensus"],
            )
            html_txt = Path(exported.html_path).read_text(encoding="utf-8")
            self.assertIn(html.escape(LAB_SAFETY_BANNER), html_txt)
            self.assertIn("Structured Findings by Organ System (RSNA)", html_txt)
            self.assertIn("Multi-Organ Quantitative &amp; HU Biomarker Panel", html_txt)
            self.assertIn("VERIFIED_FINDING", html_txt)
            self.assertIn("UNCALIBRATED", html_txt)
            self.assertNotIn("HIGH_CONFIDENCE_MULTI_MODEL", html_txt)
            if importlib.util.find_spec("reportlab") is not None:
                self.assertEqual(exported.pdf_status, "GENERATED_REPORTLAB")
                self.assertIsNotNone(exported.pdf_path)
                self.assertTrue(Path(exported.pdf_path).read_bytes().startswith(b"%PDF"))
            else:
                self.assertTrue(exported.pdf_status.startswith("SKIPPED_NO_PDF_ENGINE"))


if __name__ == "__main__":
    unittest.main()
