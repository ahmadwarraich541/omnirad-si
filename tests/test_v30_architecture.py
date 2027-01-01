"""
Offline CPU Unit Tests for Radiology AI Workflow v3.0 Architecture (`tests/test_v30_architecture.py`).

Verifies all 7 v3.0 subsystems on synthetic 3D volumes and mock transports (zero GPU weights required):
  1. Multi-series triage, contrast-phase auto-classifier & multi-phase enhancement curves
  2. Decoupled Stage 1 -> Stage 2 -> Stage 3 -> Stage 4 JSON contracts (5 liver lesions,
     99% kidney fallback rejection, renal cyst + pancreatic calcifications, CT-only guard)
  3. MedGemma 2 3-window HU RGB slicer, `<|channel>thought` stripping & bladder-ascites gate
  4. Anatomical VLM router (`abdomen -> Merlin`, `chest -> CT-CHAT`, `chest_abdomen -> both`)
  5. DICOM-SEG / DICOM-SR schema validation & Orthanc DICOMweb mock round-trip (QIDO/WADO/STOW)
  6. Clean report formatting, entity scoring benchmark helper, & v3.0 consensus reconciliation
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

from config.profiles import get_compute_profile, route_3d_vlm_models
from pipeline.adapters.vista3d_adapter import Vista3DConfig
from pipeline.consensus_engine import reconcile_three_model_consensus
from pipeline.dicom_export import (
    export_masks_to_dicom_seg,
    export_report_to_dicom_sr,
    push_clinical_exports_to_orthanc,
    validate_dicom_seg_schema,
    validate_dicom_sr_schema,
)
from pipeline.multi_series_engine import (
    classify_series_contrast_phase,
    compute_multiphase_enhancement_curve,
    select_primary_reference_series,
    triage_study_series,
)
from pipeline.pacs_client import OrthancDICOMwebClient
from pipeline.report_drafter import normalize_pathology_item, validate_structured_report_dict
from pipeline.stage1_anatomy import run_stage1_anatomy
from pipeline.stage2_detection import run_stage2_detection
from pipeline.stage3_segmentation import build_vista3d_point_prompts, run_stage3_segmentation
from pipeline.stage4_classification import run_stage4_classification
from pipeline.vlm import (
    build_medgemma2_multimodal_messages,
    encode_ct_slice_medgemma2_rgb,
    strip_thinking_channel,
)
from research_benchmarks import should_run_ct_chat
from scripts.evaluate_3d_vlms import render_comparison_markdown, score_prediction_against_ground_truth
from pipeline.vlm.base import VLMVolumePrediction


def _grid_3d(nx: int, ny: int, nz: int, fill: Any = 0.0) -> list:
    return [[[fill for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]


class TestMultiSeriesPhaseAndEnhancement(unittest.TestCase):
    def test_series_triage_and_contrast_phase_classifier(self) -> None:
        nc = classify_series_contrast_phase(series_description="Plain Abdomen", aorta_hu=42.0)
        art = classify_series_contrast_phase(series_description="Arterial Bolus", aorta_hu=245.0)
        pv = classify_series_contrast_phase(series_description="Portal Venous 2mm", aorta_hu=135.0, portal_vein_hu=142.0)
        self.assertEqual(nc["phase"], "non_contrast")
        self.assertEqual(art["phase"], "arterial")
        self.assertEqual(pv["phase"], "portal_venous")

        triage = triage_study_series(
            [
                {"series_uid": "1.1", "modality": "CT", "series_description": "Topogram 0.6", "slice_count": 1, "image_type": "ORIGINAL\\PRIMARY\\LOCALIZER"},
                {"series_uid": "1.2", "modality": "SR", "series_description": "Dose Report", "slice_count": 1},
                {"series_uid": "1.3", "modality": "CT", "series_description": "Coronal MPR", "slice_count": 120, "image_orientation_patient": [1, 0, 0, 0, 0, -1]},
                {"series_uid": "1.4", "modality": "CT", "series_description": "Axial Plain", "slice_count": 210, "slice_thickness_mm": 2.5, "aorta_hu": 44.0},
                {"series_uid": "1.5", "modality": "CT", "series_description": "Axial Venous", "slice_count": 220, "slice_thickness_mm": 2.0, "aorta_hu": 132.0},
                {"series_uid": "1.6", "modality": "CT", "series_description": "Axial Thin 0.6", "slice_count": 1001, "slice_thickness_mm": 0.6, "aorta_hu": 130.0},
            ]
        )
        self.assertEqual(triage["kept_series_count"], 3)
        self.assertEqual(triage["excluded_series_count"], 3)
        self.assertEqual(triage["primary_reference_uid"], "1.5")
        primary = select_primary_reference_series(triage["kept_series"])
        self.assertEqual(primary["series_uid"], "1.5")

    def test_multiphase_enhancement_curve_cyst_vs_washout(self) -> None:
        mask = _grid_3d(4, 4, 4, False)
        mask[1][1][1] = True
        mask[2][1][1] = True

        # Non-enhancing simple cyst: ~8 HU across all phases
        cyst_curve = compute_multiphase_enhancement_curve(
            mask,
            {
                "non_contrast": _grid_3d(4, 4, 4, 8.0),
                "arterial": _grid_3d(4, 4, 4, 10.0),
                "portal_venous": _grid_3d(4, 4, 4, 11.0),
            },
        )
        self.assertEqual(cyst_curve["enhancement_pattern"], "non_enhancing_cyst_range")
        self.assertFalse(cyst_curve["venous_washout_flag"])

        # Hypervascular lesion with washout: 38 HU -> 145 HU arterial -> 90 HU venous
        hcc_curve = compute_multiphase_enhancement_curve(
            mask,
            {
                "non_contrast": _grid_3d(4, 4, 4, 38.0),
                "arterial": _grid_3d(4, 4, 4, 145.0),
                "portal_venous": _grid_3d(4, 4, 4, 90.0),
            },
        )
        self.assertTrue(hcc_curve["venous_washout_flag"])
        self.assertEqual(hcc_curve["enhancement_pattern"], "arterial_hyperenhancing_with_washout")
        self.assertGreaterEqual(hcc_curve["arterial_enhancement_delta"], 100.0)


class TestDecoupledFourStageContracts(unittest.TestCase):
    def test_stage1_to_stage4_pipeline_contracts_and_gates(self) -> None:
        # 20x12x8 synthetic CT volume at 5x5x5 mm spacing
        nx, ny, nz = 20, 12, 8
        spacing = (5.0, 5.0, 5.0)
        vol_hu = _grid_3d(nx, ny, nz, 55.0)
        monai_map = _grid_3d(nx, ny, nz, 0)

        # Liver (id=1): x in [1..12], y in [1..8], z in [1..6] -> 105 HU parenchyma (portal venous)
        for x in range(1, 13):
            for y in range(1, 9):
                for z in range(1, 7):
                    monai_map[x][y][z] = 1
                    vol_hu[x][y][z] = 105.0

        # Right kidney (id=3): x in [14..17], y in [1..5], z in [1..5]
        # Left kidney  (id=4): x in [14..17], y in [7..10], z in [1..5]
        for x in range(14, 18):
            for y in range(1, 6):
                for z in range(1, 6):
                    monai_map[x][y][z] = 3
                    vol_hu[x][y][z] = 120.0
            for y in range(7, 11):
                for z in range(1, 6):
                    monai_map[x][y][z] = 4
                    vol_hu[x][y][z] = 120.0

        # Aorta (id=8) with portal-venous attenuation (135 HU)
        for z in range(1, 7):
            monai_map[13][6][z] = 8
            vol_hu[13][6][z] = 135.0

        # Pancreas (id=5) + calcification >= 130 HU
        for x in range(5, 11):
            for y in range(9, 12):
                for z in range(2, 5):
                    monai_map[x][y][z] = 5
                    vol_hu[x][y][z] = 45.0
        vol_hu[7][10][3] = 220.0
        vol_hu[8][10][3] = 240.0

        # 10 mm cortical renal cyst inside left kidney (6 HU)
        for x in range(15, 17):
            for y in range(8, 10):
                for z in range(2, 4):
                    vol_hu[x][y][z] = 6.0

        # 5 discrete hypodense liver lesions (largest x=[1..10], y=2, z=2 -> 10*5=50 mm) + distant noise
        liver_mask = _grid_3d(nx, ny, nz, False)
        for x in range(1, 11):
            liver_mask[x][2][2] = True
            vol_hu[x][2][2] = 32.0
        for lx, ly, lz in [(2, 6, 2), (5, 6, 4), (8, 5, 3), (11, 7, 5)]:
            liver_mask[lx][ly][lz] = True
            liver_mask[lx][ly + 1][lz] = True
            liver_mask[lx][ly][lz + 1] = True
            vol_hu[lx][ly][lz] = 35.0
            vol_hu[lx][ly + 1][lz] = 35.0
            vol_hu[lx][ly][lz + 1] = 35.0
        liver_mask[19][11][7] = True  # distant stray noise voxel outside liver

        # Whole-kidney false-positive tumor mask covering 99% of normal right kidney (<8 HU delta)
        bad_kidney_mask = _grid_3d(nx, ny, nz, False)
        for x in range(14, 18):
            for y in range(1, 6):
                for z in range(1, 6):
                    bad_kidney_mask[x][y][z] = True
        bad_kidney_mask[14][1][1] = False

        # Companion co-registered non-contrast volume (aorta = 45 HU, pancreatic calcifications = 220-240 HU)
        nc_vol = [[[v for v in row] for row in plane] for plane in vol_hu]
        for z in range(1, 7):
            nc_vol[13][6][z] = 45.0
        for x in range(1, 13):
            for y in range(1, 9):
                for z in range(1, 7):
                    if nc_vol[x][y][z] == 105.0:
                        nc_vol[x][y][z] = 55.0
        phase_vols = {"non_contrast": nc_vol, "portal_venous": vol_hu}

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            # V2 contrast-phase guard: single-phase portal-venous (aorta=135 HU) MUST suppress 220-240 HU foci
            s1_pv_only = run_stage1_anatomy(
                volume_hu=vol_hu,
                spacing_mm=spacing,
                monai_label_map=monai_map,
                output_json_path=td_p / "stage1_pv_only.json",
            )
            self.assertEqual(s1_pv_only["detected_contrast_phase"], "portal_venous / venous")
            self.assertEqual(len(s1_pv_only["organ_panel"]["calcification_findings"]), 0)

            # With co-registered non-contrast phase, calcifications are accurately detected end-to-end
            s1 = run_stage1_anatomy(
                volume_hu=vol_hu,
                spacing_mm=spacing,
                monai_label_map=monai_map,
                output_json_path=td_p / "stage1_anatomy.json",
                phase_hu_volumes=phase_vols,
            )
            self.assertEqual(s1["stage"], "stage1_anatomy")
            self.assertEqual(s1["detected_contrast_phase"], "portal_venous / venous")
            self.assertGreaterEqual(len(s1["cyst_findings"]), 1)
            self.assertGreaterEqual(len(s1["organ_panel"]["calcification_findings"]), 1)

            s2 = run_stage2_detection(
                volume_hu=vol_hu,
                organ_label_map=s1["_fused_atlas"],
                spacing_mm=spacing,
                organ_panel=s1["organ_panel"],
                phase_hu_volumes=phase_vols,
                segmentation_candidates=[("liver tumor", liver_mask, {"detected": True, "mean_probability_pct": 80.0})],
                output_json_path=td_p / "stage2_detections.json",
            )
            self.assertEqual(s2["stage"], "stage2_detections")
            self.assertGreaterEqual(s2["candidate_count"], 3)

            s3 = run_stage3_segmentation(
                volume_hu=vol_hu,
                organ_label_map=s1["_fused_atlas"],
                spacing_mm=spacing,
                stage2_candidates=s2["candidates"],
                candidate_masks={"liver tumor": liver_mask, "kidney tumor": bad_kidney_mask},
                phase_hu_volumes=phase_vols,
                output_json_path=td_p / "stage3_segmentations.json",
            )
            self.assertEqual(s3["stage"], "stage3_segmentations")
            liver_item = next(x for x in s3["verified_lesions"] if x["prompt"] == "liver tumor")
            self.assertEqual(liver_item["lesion_count"], 5)
            self.assertAlmostEqual(liver_item["largest_lesion"]["max_3d_diameter_mm"], 50.0, delta=6.0)
            self.assertTrue(any(r.get("prompt") == "kidney tumor" and r.get("status") == "whole_organ_fallback_rejected" for r in s3["rejected_candidates"]))

            pts = build_vista3d_point_prompts(None, (5.0, 2.0, 2.0), (nx, ny, nz))
            self.assertEqual(pts["batch_size"], 1)
            self.assertEqual(pts["point_labels"][0], 1)
            self.assertTrue(all(lbl == 0 for lbl in pts["point_labels"][1:]))

            s4 = run_stage4_classification(
                stage3_payload=s3,
                phase_hu_volumes=phase_vols,
                lesion_masks=s3["_verified_masks"],
                organ_panel=s1["organ_panel"],
                output_json_path=td_p / "stage4_classifications.json",
            )
            self.assertEqual(s4["stage"], "stage4_classifications")
            cats = {c["finding_name"]: c["lesion_category"] for c in s4["classified_findings"]}
            self.assertEqual(cats.get("liver tumor"), "solid_hypodense_mass")
            self.assertEqual(cats.get("kidney cyst"), "simple_cyst")
            self.assertTrue(
                any("pancreatic calcif" in k.lower() and v == "calcification_or_calculus" for k, v in cats.items()),
                msg=f"Expected pancreatic calcification entry in {cats}",
            )

            for fn in ("stage1_anatomy.json", "stage2_detections.json", "stage3_segmentations.json", "stage4_classifications.json"):
                self.assertTrue((td_p / fn).is_file())

    def test_vista3d_ct_only_rejects_mri_checkpoint(self) -> None:
        with self.assertRaises(ValueError):
            Vista3DConfig(model_id="nvidia/NV-Segment-CTMR")
        ok_cfg = Vista3DConfig(model_id="nvidia/NV-Segment-CT")
        self.assertEqual(ok_cfg.model_id, "nvidia/NV-Segment-CT")


class TestMedGemma2RouterAndPACS(unittest.TestCase):
    def test_medgemma2_3window_rgb_and_thinking_strip_and_bladder_gate(self) -> None:
        hu_2d = [
            [-1000.0, -150.0, 250.0],
            [400.0, -200.0, 1000.0],
        ]
        rgb = encode_ct_slice_medgemma2_rgb(hu_2d)
        # -150 HU -> R=0; 250 HU -> R=255
        self.assertEqual(rgb[0][1][0], 0)
        self.assertEqual(rgb[0][2][0], 255)
        # -1000 HU -> G=0; 400 HU -> G=255
        self.assertEqual(rgb[0][0][1], 0)
        self.assertEqual(rgb[1][0][1], 255)
        # -200 HU -> B=0; 1000 HU -> B=255
        self.assertEqual(rgb[1][1][2], 0)
        self.assertEqual(rgb[1][2][2], 255)

        clean, trace = strip_thinking_channel("<|channel>thought\nInternal check...\n<channel|>{\"ok\": true}")
        self.assertEqual(clean, '{"ok": true}')
        self.assertIn("Internal check", trace or "")

        msgs = build_medgemma2_multimodal_messages(
            slice_images_and_labels=[("IMG_DUMMY", "SLICE 1")],
            prompt_text="Assess CT.",
            max_soft_tokens=70,
            anatomical_context={"urinary_bladder_context": {"detected": True, "bladder_z_min": 5, "bladder_z_max": 12, "volume_cc": 180.0}},
        )
        content = msgs[0]["content"]
        self.assertEqual(content[1]["type"], "image")
        self.assertIn("Urinary bladder is localized to Z=5..12", content[-1]["text"])

    def test_anatomical_vlm_router_and_profiles(self) -> None:
        t4 = get_compute_profile("colab_t4")
        hosp = get_compute_profile("hospital_24gb")
        self.assertEqual(t4.medgemma_model_id, "google/medgemma-2-E4B-it")
        self.assertTrue(t4.medgemma_load_in_4bit)
        self.assertEqual(hosp.medgemma_model_id, "google/medgemma-2-E4B-it")
        self.assertTrue(hosp.enable_merlin and hosp.enable_pacs_push and hosp.enable_monailabel)

        # v3.1 commercial-clean router: CT-CHAT is permanently disabled in production routes
        self.assertEqual(route_3d_vlm_models("abdomen", lung_volume_cc=0.0), {"merlin": True, "ct_chat": False})
        self.assertEqual(route_3d_vlm_models("chest", lung_volume_cc=2200.0), {"merlin": False, "ct_chat": False})
        self.assertEqual(route_3d_vlm_models("chest_abdomen", lung_volume_cc=2200.0), {"merlin": True, "ct_chat": False})
        self.assertEqual(route_3d_vlm_models("abdomen", lung_volume_cc=1100.0), {"merlin": True, "ct_chat": False})
        self.assertFalse(should_run_ct_chat("abdomen", lung_volume_cc=100.0))
        self.assertTrue(should_run_ct_chat("chest", lung_volume_cc=1500.0))

    def test_dicom_seg_sr_schemas_and_mock_orthanc_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            mask = _grid_3d(4, 4, 4, False)
            mask[1][1][1] = True
            seg_path, _, seg_meta = export_masks_to_dicom_seg(
                masks_xyz={"liver": mask, "liver tumor": mask},
                source_dicom_dir=None,
                output_path=td_p / "test.seg.dcm",
                study_metadata={"study_instance_uid": "1.2.3", "series_instance_uid": "1.2.3.4"},
            )
            self.assertTrue(Path(seg_path).is_file())
            validate_dicom_seg_schema(seg_meta)

            rep = validate_structured_report_dict(
                {
                    "technique": "Contrast CT",
                    "clinical_indication": "Lesion staging",
                    "findings": "Focal hepatic lesion 50.0 mm.",
                    "pathology_findings": [normalize_pathology_item({"prompt": "liver tumor", "volume_cc": 2.5, "max_3d_diameter_mm": 50.0, "mean_hu": 35.0})],
                    "impression": ["Unconfirmed single-model alert (requires radiologist review): liver tumor."],
                    "discordance_alerts": ["Alert A", "Alert A"],
                    "uncertainty_and_limitations": "Single-phase CT limitations.",
                }
            )
            self.assertEqual(len(rep.discordance_alerts), 1)
            sr_path, _, sr_payload = export_report_to_dicom_sr(
                report=rep.to_dict(),
                consensus={"inter_model_agreement": {"overall_agreement_state": "PARTIAL_2_MODEL_CONSENSUS"}},
                study_metadata={"study_instance_uid": "1.2.3", "series_instance_uid": "1.2.3.4"},
                output_path=td_p / "test.sr.dcm",
            )
            self.assertTrue(Path(sr_path).is_file())
            validate_dicom_sr_schema(sr_payload)

            # Mock Orthanc QIDO-RS, WADO-RS, STOW-RS round-trip
            calls = []

            def _mock_http(method, url, headers, body, timeout):
                calls.append((method, url))
                if method == "GET" and url.endswith("/studies?limit=25"):
                    return 200, {"content-type": "application/dicom+json"}, json.dumps([{"0020000D": {"Value": ["1.2.3"]}}]).encode()
                if method == "GET" and "/studies/1.2.3/series" in url:
                    return 200, {"content-type": "application/dicom+json"}, json.dumps([{"0020000E": {"Value": ["1.2.3.4"]}}]).encode()
                if method == "GET" and url.endswith("/studies/1.2.3"):
                    raw = b"--bnd123\r\nContent-Type: application/dicom\r\n\r\nFAKE_DCM_BYTES\r\n--bnd123--\r\n"
                    return 200, {"content-type": 'multipart/related; type="application/dicom"; boundary=bnd123'}, raw
                if method == "POST" and url.endswith("/studies"):
                    return 200, {"content-type": "application/dicom+json"}, b'{"00081199":{"Value":[]}}'
                return 404, {}, b""

            client = OrthancDICOMwebClient(url="http://mock-orthanc:8042/dicom-web", http_transport=_mock_http)
            studies = client.search_studies()
            self.assertEqual(studies[0]["study_instance_uid"], "1.2.3")
            series = client.search_series("1.2.3")
            self.assertEqual(series[0]["series_instance_uid"], "1.2.3.4")
            pulled = client.retrieve_study("1.2.3", td_p / "pulled")
            self.assertEqual(pulled["instance_count"], 1)
            fake_dcm = td_p / "fake_seg.dcm"
            fake_dcm.write_bytes(b"DICM_STOW_BYTES")
            stow_res = client.store_instances([fake_dcm])
            self.assertEqual(stow_res["status"], "UPLOADED")

            cons = reconcile_three_model_consensus(
                prompt="liver",
                primary_measurement={"detected": True, "mean_probability_pct": 95.0, "volume_cc": 1400.0, "max_diameter_mm": 210.0},
                model2_result={"status": "COMPLETED", "model_name": "MONAI", "measurement": {"detected": True, "mean_probability_pct": 94.0, "volume_cc": 1410.0, "max_diameter_mm": 212.0}},
                medgemma_blinded={"target_visually_present": True, "token_probability_pct": 90.0, "screening_checklist": {"suspicious_slice_indices": [1, 2], "fluid_collections": [{"detected": True, "description": "ascites", "organ_or_location": "pelvis", "slice_range": "1-2"}]}},
                precomputed_spatial_dice_pct=93.0,
                organ_panel={"detected_contrast_phase": "portal_venous", "urinary_bladder_context": {"detected": True, "bladder_z_min": 0, "bladder_z_max": 3, "volume_cc": 180.0}},
            )
            self.assertEqual(len(cons.suppressed_artifacts), 1)
            self.assertEqual(cons.suppressed_artifacts[0]["status"], "pelvic_bladder_overlap_unverified")

    def test_vlm_benchmark_scoring_and_markdown(self) -> None:
        pred = VLMVolumePrediction(
            model_name="MedGemma 2",
            model_id="google/medgemma-2-E4B-it",
            status="COMPLETED",
            findings=["Multiple hypodense hepatic metastases", "Left renal cyst"],
            narrative_report="Multiple hepatic metastases and simple renal cyst seen.",
            latency_sec=4.2,
            peak_vram_mb=5120.0,
        )
        score = score_prediction_against_ground_truth(
            pred,
            "Findings: multiple hepatic metastases and a simple left renal cyst with pancreatic calcifications.",
        )
        self.assertGreater(score["entity_recall"], 0.5)
        self.assertEqual(score["false_positive_rate"], 0.0)
        md = render_comparison_markdown([score])
        self.assertIn("MedGemma 2", md)


if __name__ == "__main__":
    unittest.main()
