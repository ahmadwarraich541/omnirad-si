"""
Offline Unit Tests for Multi-Model 3D CT Radiologist Co-Pilot (v2.6).

Verifies all 8 PA1 blind-validation fixes without requiring GPU/NumPy/SciPy:
  1. 5 discrete liver lesions + 1 stray distant noise voxel -> lesion_count=5,
     largest lesion ~50 mm (NOT 582 mm), stray noise clipped outside liver.
  2. Kidney tumor covering 99% of normal kidney at same HU -> rejected as
     `whole_organ_fallback_rejected`.
  3. Deterministic 10 mm simple cortical renal cyst (5 HU inside 35 HU kidney) +
     pancreatic calcifications (220 HU inside pancreas) + plain CT phase detection.
  4. MedGemma pelvic-bladder ascites alert restricted to bladder Z-slices ->
     suppressed as `pelvic_bladder_overlap_unverified`, zero `(None cc, mean None HU)`.
  5. Zero duplicate `discordance_alerts`, zero `"at within"`, permanent `finding_name`
     normalization, differential diagnosis synthesis, and single-model alerts never
     labeled `"Confirmed"` in `impression`.
"""

from __future__ import annotations

import html
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.consensus_engine import reconcile_three_model_consensus
from pipeline.hu_biomarkers import (
    DEFAULT_ORGAN_ID_TO_NAME,
    extract_multi_organ_biomarker_panel,
)
from pipeline.lesion_analysis import (
    analyze_pathology_components,
    clean_location_phrase,
    format_spacing_mm,
)
from pipeline.report_drafter import (
    format_finding_metrics_brief,
    normalize_pathology_item,
    synthesize_differential_diagnoses,
    validate_structured_report_dict,
)
from pipeline.report_exporter import LAB_SAFETY_BANNER, export_draft_reports
from pipeline.segment_measure import REGION_PATHOLOGY_PANELS


def _grid3d(nx: int, ny: int, nz: int, fill: float) -> list:
    return [[[fill for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]


def _fill_box(grid: list, x0: int, x1: int, y0: int, y1: int, z0: int, z1: int, val: float) -> None:
    for x in range(x0, x1):
        for y in range(y0, y1):
            for z in range(z0, z1):
                grid[x][y][z] = val


class TestConnectedComponentLesionEngine(unittest.TestCase):
    def test_five_discrete_liver_lesions_and_distant_stray_noise_clipped(self) -> None:
        # 64 x 20 x 20 volume at 10 mm isotropic spacing (1 voxel = 1.0 cc)
        # Liver sits in x=2..22, y=2..18, z=2..18 (portal venous 95 HU)
        # Stray distant noise voxel sits at x=61 (~580 mm away from liver!)
        nx, ny, nz = 64, 20, 20
        spacing = (10.0, 10.0, 10.0)
        vol_hu = _grid3d(nx, ny, nz, 10.0)
        org_map = _grid3d(nx, ny, nz, 0)
        lesion_mask = _grid3d(nx, ny, nz, 0)

        _fill_box(org_map, 2, 22, 2, 18, 2, 18, 1)  # liver (id=1)
        _fill_box(vol_hu, 2, 22, 2, 18, 2, 18, 95.0)

        # Lesion 1 (largest): 5x3x3 = 45 cc, longest axis = 50 mm (3D diagonal ~52-58 mm) at 38 HU
        _fill_box(lesion_mask, 4, 9, 4, 7, 4, 7, 1)
        _fill_box(vol_hu, 4, 9, 4, 7, 4, 7, 38.0)

        # Lesions 2-5: four separate 2x2x2 = 8 cc lesions well-separated inside liver
        for (bx, by, bz) in [(12, 4, 4), (17, 4, 4), (4, 12, 12), (14, 12, 12)]:
            _fill_box(lesion_mask, bx, bx + 2, by, by + 2, bz, bz + 2, 1)
            _fill_box(vol_hu, bx, bx + 2, by, by + 2, bz, bz + 2, 42.0)

        # Stray distant noise voxel ~580 mm away outside liver
        lesion_mask[61][17][17] = 1
        vol_hu[61][17][17] = 45.0

        res = analyze_pathology_components(
            prompt="liver tumor",
            binary_mask=lesion_mask,
            volume_hu=vol_hu,
            spacing_mm=spacing,
            organ_label_map=org_map,
            organ_id_to_name=DEFAULT_ORGAN_ID_TO_NAME,
            mean_probability_pct=88.0,
        )

        self.assertTrue(res["plausible"], msg=f"Unexpected rejection: {res['rejection_reasons']}")
        self.assertEqual(res["lesion_count"], 5)
        self.assertEqual(res["discarded_outside_host_count"], 1)
        self.assertEqual(len(res["lesions"]), 5)
        self.assertAlmostEqual(res["total_volume_cc"], 45.0 + 4 * 8.0, places=2)
        # Largest lesion must be ~50-65 mm, NEVER the ~582 mm cross-volume span!
        largest_diam = res["largest_lesion"]["max_3d_diameter_mm"]
        self.assertGreaterEqual(largest_diam, 48.0)
        self.assertLessEqual(largest_diam, 65.0)
        self.assertEqual(res["max_3d_diameter_mm"], largest_diam)
        self.assertEqual(res["attenuation_characterization"], "hypodense / solid-indeterminate")
        self.assertLess(res["hu_delta"], -40.0)
        self.assertNotIn("at within", res["anatomical_location"].lower())

    def test_whole_organ_fallback_kidney_tumor_rejected(self) -> None:
        # Left kidney (id=4): 5x5x5 = 125 cc at 32 HU; candidate "kidney tumor" covers 124/125 voxels (99.2%) at 31 HU
        nx, ny, nz = 10, 10, 10
        spacing = (10.0, 10.0, 10.0)
        vol_hu = _grid3d(nx, ny, nz, 5.0)
        org_map = _grid3d(nx, ny, nz, 0)
        tumor_mask = _grid3d(nx, ny, nz, 0)

        _fill_box(org_map, 2, 7, 2, 7, 2, 7, 4)   # kidney_left (125 voxels = 125 cc)
        _fill_box(vol_hu, 2, 7, 2, 7, 2, 7, 32.0)
        _fill_box(tumor_mask, 2, 7, 2, 7, 2, 7, 1)
        tumor_mask[2][2][2] = 0  # 124/125 = 99.2% of host kidney
        _fill_box(vol_hu, 2, 7, 2, 7, 3, 7, 31.0)

        res = analyze_pathology_components(
            prompt="kidney tumor",
            binary_mask=tumor_mask,
            volume_hu=vol_hu,
            spacing_mm=spacing,
            organ_label_map=org_map,
            organ_id_to_name=DEFAULT_ORGAN_ID_TO_NAME,
            mean_probability_pct=84.0,
        )

        self.assertFalse(res["plausible"])
        self.assertEqual(res["status"], "REJECTED_LOW_PLAUSIBILITY")
        self.assertTrue(
            any("whole_organ_fallback_rejected" in r for r in res["rejection_reasons"]),
            msg=f"Expected whole_organ_fallback_rejected in {res['rejection_reasons']}",
        )


class TestDeterministicBiomarkerDetectors(unittest.TestCase):
    def test_cortical_renal_cyst_pancreatic_calcifications_and_plain_phase(self) -> None:
        # 24 x 16 x 18 volume at 2.5 mm isotropic spacing (1 voxel = 15.625 mm3 = 0.015625 cc)
        nx, ny, nz = 24, 16, 18
        spacing = (2.5, 2.5, 2.5)
        vol_hu = _grid3d(nx, ny, nz, 0.0)
        org_map = _grid3d(nx, ny, nz, 0)

        # Aorta (id=8): plain CT at 42 HU (< 65 HU -> non_contrast)
        _fill_box(org_map, 0, 2, 0, 2, 2, 16, 8)
        _fill_box(vol_hu, 0, 2, 0, 2, 2, 16, 42.0)

        # Left kidney (id=4): 10x10x14 box at 35 HU, containing a 4x4x4 (10mm x 10mm x 10mm = 1.0 cc) cyst at 5 HU in lower pole
        _fill_box(org_map, 3, 13, 2, 12, 2, 16, 4)
        _fill_box(vol_hu, 3, 13, 2, 12, 2, 16, 35.0)
        _fill_box(vol_hu, 6, 10, 5, 9, 4, 8, 5.0)

        # Pancreas (id=5): 9x8x8 box at 40 HU, containing a 2x2x2 calcification cluster at 220 HU
        _fill_box(org_map, 14, 23, 3, 11, 5, 13, 5)
        _fill_box(vol_hu, 14, 23, 3, 11, 5, 13, 40.0)
        _fill_box(vol_hu, 17, 19, 6, 8, 8, 10, 220.0)

        panel = extract_multi_organ_biomarker_panel(
            volume_hu=vol_hu,
            organ_label_map=org_map,
            spacing_mm=spacing,
            organ_id_to_name=DEFAULT_ORGAN_ID_TO_NAME,
        )

        self.assertEqual(panel["detected_contrast_phase"], "non_contrast (plain)")

        cysts = panel["cyst_findings"]
        self.assertTrue(
            any(c["organ"] == "kidney_left" and c["max_3d_diameter_mm"] >= 9.0 and c["mean_hu"] == 5.0 for c in cysts),
            msg=f"Expected 10 mm cortical renal cyst in {cysts}",
        )

        calcs = panel["calcification_findings"]
        self.assertTrue(
            any(c["organ"] == "pancreas" and c["peak_hu"] == 220.0 and "chronic calcific pancreatitis" in c["finding_name"].lower() for c in calcs),
            msg=f"Expected pancreatic calcifications in {calcs}",
        )


class TestAscitesGateSchemaAndDifferentialSynthesis(unittest.TestCase):
    def test_pelvic_bladder_ascites_suppressed_and_no_glitches(self) -> None:
        organ_panel = {
            "status": "COMPLETED",
            "organ_count": 3,
            "detected_contrast_phase": "portal_venous / venous",
            "organs": {
                "liver": {"volume_cc": 1479.6, "max_3d_diameter_mm": 225.4, "mean_hu": 92.1},
                "urinary_bladder": {"volume_cc": 320.4, "max_3d_diameter_mm": 98.0, "mean_hu": 8.2, "z_min": 0, "z_max": 24},
            },
            "urinary_bladder_context": {
                "volume_cc": 320.4,
                "mean_hu": 8.2,
                "bladder_z_min": 0,
                "bladder_z_max": 24,
                "distended": True,
            },
            "extravesical_peritoneal_fluid": {"detected": False, "volume_cc": 0.0},
            "diffuse_disease_flags": [],
            "calcification_findings": [],
            "cyst_findings": [],
        }

        cons = reconcile_three_model_consensus(
            prompt="liver",
            primary_measurement={"prompt": "liver", "detected": True, "mean_probability_pct": 97.0, "volume_cc": 1479.6, "max_diameter_mm": 225.4},
            model2_result={"status": "COMPLETED_MONAI_BUNDLE", "model_name": "MONAI SegResNet", "measurement": {"detected": True, "mean_probability_pct": 95.0, "volume_cc": 1470.0, "max_diameter_mm": 224.0}},
            medgemma_blinded={
                "target_visually_present": True,
                "token_probability_pct": 81.0,
                "visual_summary": "Liver appears homogeneous; pelvic fluid seen in inferior slices.",
                "additional_visual_findings": ["Large amount of ascites", "Large amount of ascites"],
                "screening_checklist": {
                    "fluid_collections": {
                        "detected": True,
                        "organ_or_location": "pelvis / ascites",
                        "slice_range": "Z=2..20",
                        "description": "Large amount of ascites",
                    },
                    "suspicious_slice_indices": [4, 10, 18],
                },
            },
            precomputed_spatial_dice_pct=96.2,
            organ_panel=organ_panel,
        )

        # Ascites restricted to bladder Z=0..24 must be suppressed and NOT promoted!
        self.assertGreaterEqual(len(cons.suppressed_artifacts), 1)
        self.assertTrue(all(a["status"] == "pelvic_bladder_overlap_unverified" for a in cons.suppressed_artifacts))
        self.assertFalse(any("ascites" in pf.finding_name.lower() for pf in cons.pathology_finding_consensus))
        self.assertFalse(any("ascites" in df.finding.lower() for df in cons.discordant_or_contradicted_findings))

        # Test permanent KeyError fix, zero '(None cc, mean None HU)', zero 'at within', deduplicated alerts
        norm_visual = normalize_pathology_item({
            "prompt": "liver tumor",
            "anatomical_location": "at within right hepatic lobe",
            "volume_cc": None,
            "mean_hu": None,
        })
        self.assertEqual(norm_visual["finding_name"], "liver tumor")
        self.assertEqual(norm_visual["anatomical_location"], "within right hepatic lobe")
        brief = format_finding_metrics_brief(norm_visual)
        self.assertEqual(brief, "(visual screen alert; no 3D mask quantified)")
        self.assertNotIn("None", brief)
        self.assertEqual(clean_location_phrase("at within left kidney (lower pole)"), "within left kidney (lower pole)")
        self.assertEqual(format_spacing_mm([0.6123, 0.6123, 2.5]), "0.61 × 0.61 × 2.50 mm")

        # Test deduplication of discordance_alerts + truthful impression + differential synthesis + exporter
        diffs = synthesize_differential_diagnoses(
            pathology_items=[
                {"finding_name": "liver tumor", "anatomical_location": "within right hepatic lobe", "lesion_count": 5, "volume_cc": 77.0, "max_3d_diameter_mm": 50.2, "mean_hu": 38.0, "attenuation_characterization": "hypodense / solid-indeterminate"},
                {"finding_name": "pancreatic calcifications (suggestive of chronic calcific pancreatitis)", "anatomical_location": "within pancreatic body", "mean_hu": 220.0},
                {"finding_name": "left kidney (lower pole) simple cortical cyst", "anatomical_location": "within left kidney (lower pole)", "volume_cc": 1.0, "max_3d_diameter_mm": 10.0, "mean_hu": 5.0},
            ],
            organ_panel=organ_panel,
        )
        self.assertGreaterEqual(len(diffs), 3)
        self.assertTrue(any("hepatic metastases" in ", ".join(d["ranked_differentials"]).lower() for d in diffs))
        self.assertTrue(any("chronic calcific pancreatitis" in ", ".join(d["ranked_differentials"]).lower() for d in diffs))
        self.assertTrue(any("bosniak i" in ", ".join(d["ranked_differentials"]).lower() for d in diffs))

        rep = validate_structured_report_dict({
            "technique": f"Abdominal CT ({format_spacing_mm([0.612, 0.612, 2.5])}).",
            "clinical_indication": "Evaluate liver and pancreas.",
            "findings": "Liver measures 1479.6 cc (225.4 mm). Multiple hypodense hepatic lesions noted.",
            "pathology_findings": [norm_visual],
            "differential_diagnoses": diffs,
            "impression": [
                "Unconfirmed single-model alert (requires radiologist review): liver tumor within right hepatic lobe (visual screen alert; no 3D mask quantified)."
            ],
            "discordance_alerts": [
                "MedGemma: incidental observation",
                "MedGemma: incidental observation",
                "MedGemma: incidental observation",
            ],
            "uncertainty_and_limitations": "2.50 mm slice thickness; single-model alert requires radiologist sign-off.",
        })
        self.assertEqual(len(rep.discordance_alerts), 1)
        self.assertFalse(any("confirmed" in line.lower() and "unconfirmed" not in line.lower() for line in rep.impression))

        with tempfile.TemporaryDirectory() as tmpdir:
            exported = export_draft_reports(
                output_dir=tmpdir,
                report=rep.to_dict(),
                measurements_payload={
                    "study_metadata": {"modality": "CT", "detected_contrast_phase": "portal_venous / venous", "preprocessed_spacing_mm": [0.612, 0.612, 2.5]},
                    "measurement": {"prompt": "liver", "detected": True, "mean_probability_pct": 97.0, "volume_cc": 1479.6, "max_diameter_mm": 225.4},
                },
                consensus=cons.to_dict(),
                audit_log={"audit_status": "PASSED", "timestamp_utc": "2026-12-05T16:00:00Z"},
                organ_panel=organ_panel,
            )
            html_txt = Path(exported.html_path).read_text(encoding="utf-8")
            self.assertIn(html.escape(LAB_SAFETY_BANNER), html_txt)
            self.assertIn("Structured Diagnostic Synthesis &amp; Differential Considerations", html_txt)
            self.assertIn("0.61 × 0.61 × 2.50 mm", html_txt)
            self.assertNotIn("None cc", html_txt)
            self.assertNotIn("at within", html_txt)

    def test_region_sweep_presets_include_v26_targets(self) -> None:
        self.assertIn("pancreatic cyst", REGION_PATHOLOGY_PANELS["abdomen"])
        self.assertIn("liver cyst", REGION_PATHOLOGY_PANELS["abdomen"])
        self.assertIn("chest_abdomen", REGION_PATHOLOGY_PANELS)
        self.assertIn("lung consolidation", REGION_PATHOLOGY_PANELS["chest"])
        self.assertIn("hydrocephalus", REGION_PATHOLOGY_PANELS["head"])


class TestRadiologicalVisualizationOrientation(unittest.TestCase):
    def test_axial_and_coronal_radiological_flip_and_sagittal_unchanged(self) -> None:
        from pipeline.visualize import orient_slice_radiological

        # Canonical RAS 2D slice (X: 0=Left, 1=Right; Y or Z: 0=Post/Inf, 2=Ant/Sup)
        slice_ras = [
            ["L_P", "L_M", "L_A"],  # x=0 (Patient Left)
            ["R_P", "R_M", "R_A"],  # x=1 (Patient Right)
        ]

        axial = orient_slice_radiological(slice_ras, "axial")
        # Top row = Anterior; Viewer Left (col 0) = Patient Right; Viewer Right (col 1) = Patient Left
        self.assertEqual(axial[0], ["R_A", "L_A"])
        self.assertEqual(axial[1], ["R_M", "L_M"])
        self.assertEqual(axial[2], ["R_P", "L_P"])

        coronal = orient_slice_radiological(slice_ras, "coronal")
        # Top row = Superior; Viewer Left = Patient Right; Viewer Right = Patient Left
        self.assertEqual(coronal[0], ["R_A", "L_A"])
        self.assertEqual(coronal[2], ["R_P", "L_P"])

        sagittal = orient_slice_radiological(slice_ras, "sagittal")
        # Sagittal is rot90 CCW only (no horizontal flip)
        self.assertEqual(sagittal[0], ["L_A", "R_A"])
        self.assertEqual(sagittal[2], ["L_P", "R_P"])

    def test_overlay_rl_markers_renders_subtle_left_right_edge_markers(self) -> None:
        from PIL import Image
        from pipeline.visualize import overlay_rl_markers

        blank = Image.new("RGB", (384, 384), color=(0, 0, 0))
        marked = overlay_rl_markers(blank)
        self.assertEqual(marked.size, (384, 384))
        self.assertEqual(marked.mode, "RGB")

        # Verify subtle bright marker pixels exist near mid-left ("R") and mid-right ("L") edges
        left_band = [
            marked.getpixel((x, y))
            for x in range(4, 32)
            for y in range(170, 215)
        ]
        right_band = [
            marked.getpixel((x, y))
            for x in range(352, 380)
            for y in range(170, 215)
        ]
        center_pixel = marked.getpixel((192, 192))

        self.assertTrue(any(r > 100 and g > 100 and b > 100 for r, g, b in left_band))
        self.assertTrue(any(r > 100 and g > 100 and b > 100 for r, g, b in right_band))
        self.assertEqual(center_pixel, (0, 0, 0))


if __name__ == "__main__":
    unittest.main()
