"""
Offline Pure-Python CPU Unit Tests for OmniRad SI v4.0 Sprint 3 (`tests/test_v40_sprint3.py`).

Validates:
  1. Profile- and token-budget-specific VLM ceiling config (`config/vlm_ceilings.json`)
  2. Anatomy-specific regional 3-window RGB encoders (`thorax_breast_axilla`, `abdomen`, `pelvis_bones`)
  3. Deterministic candidate prioritization preventing dense fibroglandular breast tissue from flooding T4 caps
  4. Native-resolution `.f32.mmap` RGB slab pre-extraction surviving memmap deletion + coarse fallback
  5. Structured `CandidateVerificationResult` parsing, immutability of deterministic metrics,
     regional fallback review tagging (`detector_confirmed=False`), and per-region memory release callbacks
  6. Pre-inference `derive_input_gate_unable_flags` (`LOW_SLICE_RESOLUTION`, `CONTRAST_PHASE_INCOMPATIBLE`)
  7. `scripts/profile_vlm_kv_cache.py --dry-run` sweep (24..240 slices x 70/140 tokens) & ceiling updater
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.ingest_preprocess import cleanup_native_cache, write_native_hu_memmap
from pipeline.input_gate import derive_input_gate_unable_flags, validate_study_input
from pipeline.schemas import CandidateFinding, UnableToAssessFlag
from pipeline.visualize import (
    encode_abdomen_regional_rgb,
    encode_pelvis_bones_rgb,
    encode_thorax_breast_axilla_rgb,
    extract_candidate_rgb_slab,
    preextract_all_v4_regional_packages,
    prioritize_and_cap_region_candidates,
)
from pipeline.vlm.medgemma2_vlm import (
    MedGemma2VLM,
    load_vlm_ceiling_spec,
    parse_candidate_verification_output,
)
from scripts.profile_vlm_kv_cache import run_kv_cache_profile_sweep, update_vlm_ceilings_file


def _make_dummy_volume(nx: int, ny: int, nz: int, fill_hu: float = 40.0) -> List[List[List[float]]]:
    return [
        [[fill_hu + float(z) * 0.5 for z in range(nz)] for _ in range(ny)]
        for _ in range(nx)
    ]


class TestV40Sprint3RegionalVerifier(unittest.TestCase):
    def test_vlm_ceilings_config_and_loader(self) -> None:
        t4_70 = load_vlm_ceiling_spec("colab_t4", 70)
        t4_140 = load_vlm_ceiling_spec("colab_t4", 140)
        h24_70 = load_vlm_ceiling_spec("hospital_24gb", 70)
        h24_140 = load_vlm_ceiling_spec("hospital_24gb", 140)

        self.assertEqual(t4_70["max_slices_per_pass"], 32)
        self.assertEqual(t4_70["max_candidates_per_region"], 8)
        self.assertEqual(t4_70["vision_chunk_size"], 1)
        self.assertLess(t4_140["max_slices_per_pass"], t4_70["max_slices_per_pass"])
        self.assertGreater(h24_70["max_slices_per_pass"], t4_70["max_slices_per_pass"])
        self.assertGreater(h24_70["max_slices_per_pass"], h24_140["max_slices_per_pass"])
        self.assertEqual(h24_70["vision_chunk_size"], 2)

    def test_regional_three_window_rgb_encoders_pure_python(self) -> None:
        hu_grid = [
            [-1000.0, -90.0],
            [55.0, 650.0],
        ]
        thorax = encode_thorax_breast_axilla_rgb(hu_grid)
        abdomen = encode_abdomen_regional_rgb(hu_grid)
        pelvis = encode_pelvis_bones_rgb(hu_grid)

        # Lung air (-1000 HU): visible in thorax Red [-1350, 150], clipped to 0 in soft-tissue channels
        self.assertGreater(thorax[0][0][0], 50)
        self.assertEqual(thorax[0][0][1], 0)
        self.assertEqual(abdomen[0][0][0], 0)

        # Soft tissue / hepatic mass (55 HU): distinct liver/vascular contrast in abdomen Green [-45, 185]
        self.assertGreater(abdomen[1][0][1], 90)
        self.assertNotEqual(thorax[1][0], abdomen[1][0])

        # Pelvic fat (-90 HU): visible in pelvis Blue [-250, 150] while soft-tissue Red is low
        self.assertGreater(pelvis[0][1][2], 90)
        self.assertLess(pelvis[0][1][0], 50)

        # Cortical bone (650 HU): strongly bright in pelvis Green [-200, 1200] & thorax Blue [-100, 700]
        self.assertGreater(pelvis[1][1][1], 140)
        self.assertGreater(thorax[1][1][2], 230)

    def test_candidate_prioritization_caps_fibroglandular_flood(self) -> None:
        cands: List[CandidateFinding] = []
        for i in range(20):
            cands.append(
                CandidateFinding(
                    finding_id=f"br_hu_{i:02d}",
                    region="thorax_breast_axilla",
                    series_uid="SE1",
                    source_detector="det_hu_breast_asymmetry",
                    finding_type="breast_fibroglandular_density",
                    anatomical_location="left breast",
                    max_3d_diameter_mm=18.0 + float(i),
                    volume_cc=4.0 + float(i),
                    mean_hu=28.0,
                    raw_score=0.95,
                )
            )
        cands.append(
            CandidateFinding(
                finding_id="ln_01",
                region="thorax_breast_axilla",
                series_uid="SE1",
                source_detector="monai_lung_nodule_ct_detection",
                finding_type="pulmonary_nodule",
                anatomical_location="right upper lobe",
                max_3d_diameter_mm=7.5,
                volume_cc=0.22,
                mean_hu=-210.0,
                raw_score=0.72,
            )
        )
        cands.append(
            CandidateFinding(
                finding_id="ln_02",
                region="thorax_breast_axilla",
                series_uid="SE1",
                source_detector="monai_lung_nodule_ct_detection",
                finding_type="pulmonary_nodule",
                anatomical_location="left lower lobe",
                max_3d_diameter_mm=6.2,
                volume_cc=0.14,
                mean_hu=-180.0,
                raw_score=0.61,
            )
        )
        cands.append(
            CandidateFinding(
                finding_id="hep_01",
                region="abdomen",
                series_uid="SE1",
                source_detector="det_hu_hepatic_mass",
                finding_type="focal_hepatic_mass",
                anatomical_location="right hepatic lobe",
                max_3d_diameter_mm=42.0,
                volume_cc=28.5,
                mean_hu=42.0,
                raw_score=0.88,
            )
        )

        selected, deferred = prioritize_and_cap_region_candidates(
            cands, region="thorax_breast_axilla", max_candidates=5
        )
        sel_ids = [c.finding_id for c in selected]
        self.assertEqual(len(selected), 5)
        self.assertEqual(len(deferred), 17)
        self.assertEqual(sel_ids[:2], ["ln_01", "ln_02"])
        self.assertNotIn("hep_01", sel_ids)

    def test_preextract_native_rgb_slab_and_coarse_fallback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / "native_cache"
            vol = _make_dummy_volume(16, 16, 12, fill_hu=35.0)
            aff = (
                (1.0, 0.0, 0.0, 0.0),
                (0.0, 1.0, 0.0, 0.0),
                (0.0, 0.0, 1.0, 0.0),
                (0.0, 0.0, 0.0, 1.0),
            )
            native_ref = write_native_hu_memmap(
                volume_hu=vol,
                spacing_mm=(1.0, 1.0, 1.0),
                affine_4x4=aff,
                cache_dir=cache_dir,
                series_uid="SE_NATIVE_TEST",
                contrast_phase="portal_venous",
            )
            cand = CandidateFinding(
                finding_id="nod_1",
                region="thorax_breast_axilla",
                series_uid="SE_NATIVE_TEST",
                source_detector="monai_lung_nodule_ct_detection",
                finding_type="pulmonary_nodule",
                anatomical_location="right upper lobe",
                bbox_xyz_coarse=(2, 6, 2, 6, 2, 6),
                bbox_xyz_native=(4, 10, 4, 10, 3, 9),
                peak_z_native=6,
                peak_z_coarse=4,
                max_3d_diameter_mm=8.4,
                volume_cc=0.31,
                mean_hu=-120.0,
            )
            slab_native = extract_candidate_rgb_slab(
                candidate=cand,
                native_ref=native_ref,
                coarse_volume_hu=None,
                slab_slices=5,
                context_pad_mm=2.0,
                panel_size=64,
            )
            self.assertEqual(slab_native["source_space"], "native_memmap")
            self.assertEqual(slab_native["slice_indices"], [4, 5, 6, 7, 8])
            self.assertEqual(len(slab_native["rgb_pil_pairs"]), 5)

            # Simulate cleanup_native_cache + freeing 3D volume before VLM loads
            self.assertTrue(cleanup_native_cache(cache_dir))
            self.assertFalse(Path(native_ref.memmap_path).exists())
            for pil_img, lbl in slab_native["rgb_pil_pairs"]:
                self.assertEqual(pil_img.size, (64, 64))
                self.assertEqual(pil_img.mode, "RGB")
                self.assertIn("NATIVE_Z=", lbl)

            # Coarse fallback when native_ref is None
            coarse = _make_dummy_volume(10, 10, 8, fill_hu=50.0)
            slab_coarse = extract_candidate_rgb_slab(
                candidate=cand,
                native_ref=None,
                coarse_volume_hu=coarse,
                slab_slices=5,
                context_pad_mm=2.0,
                panel_size=48,
            )
            self.assertEqual(slab_coarse["source_space"], "coarse_fallback")
            self.assertEqual(len(slab_coarse["rgb_pil_pairs"]), 5)
            self.assertIn("COARSE_Z=", slab_coarse["rgb_pil_pairs"][0][1])

    def test_structured_candidate_verifier_immutability_and_regional_fallback(self) -> None:
        c_nod = CandidateFinding(
            finding_id="nod_v",
            region="thorax_breast_axilla",
            series_uid="SE1",
            source_detector="monai_lung_nodule_ct_detection",
            finding_type="pulmonary_nodule",
            anatomical_location="right upper lobe",
            bbox_xyz_coarse=(1, 4, 1, 4, 4, 7),
            peak_z_coarse=6,
            max_3d_diameter_mm=9.2,
            volume_cc=0.41,
            mean_hu=-190.0,
        )
        c_art = CandidateFinding(
            finding_id="nod_a",
            region="thorax_breast_axilla",
            series_uid="SE1",
            source_detector="monai_lung_nodule_ct_detection",
            finding_type="pulmonary_nodule",
            anatomical_location="left lower lobe",
            bbox_xyz_coarse=(2, 5, 2, 5, 4, 7),
            peak_z_coarse=5,
            max_3d_diameter_mm=6.0,
            volume_cc=0.11,
            mean_hu=35.0,
        )
        c_bad = CandidateFinding(
            finding_id="hep_m",
            region="abdomen",
            series_uid="SE1",
            source_detector="det_hu_hepatic_mass",
            finding_type="focal_hepatic_mass",
            anatomical_location="right hepatic lobe",
            bbox_xyz_coarse=(1, 5, 1, 5, 2, 5),
            peak_z_coarse=3,
            max_3d_diameter_mm=40.0,
            volume_cc=32.0,
            mean_hu=42.0,
        )

        # Direct parser immutability check against hallucinated metric overrides
        parsed = parse_candidate_verification_output(
            raw_text=(
                '<|channel>thought\nchecking lesion\n<channel|>'
                '```json\n'
                '{"verdict": "VERIFIED_FINDING", "artifact_subtype": null, '
                '"diameter_mm": 999.9, "volume_cc": 888.8, "mean_hu": -555.0, '
                '"verifier_raw_score": 0.91, "clinical_description": "Discrete subpleural nodule."}\n```'
            ),
            candidate=c_nod,
            verifier_model_id="mock-medgemma2",
            slice_indices_inspected=[5, 6, 7],
            tokens_per_slice=70,
        )
        self.assertEqual(parsed.verifier_status, "VERIFIED_FINDING")
        self.assertIsNone(parsed.artifact_subtype)
        self.assertEqual(parsed.verifier_raw_score, 0.91)
        self.assertEqual(c_nod.max_3d_diameter_mm, 9.2)
        self.assertEqual(c_nod.volume_cc, 0.41)
        self.assertEqual(c_nod.mean_hu, -190.0)

        coarse = _make_dummy_volume(8, 8, 9, fill_hu=40.0)
        ceiling = load_vlm_ceiling_spec("colab_t4", 70)
        packages = preextract_all_v4_regional_packages(
            candidates=[c_nod, c_art, c_bad],
            regions=("thorax_breast_axilla", "abdomen", "pelvis_bones"),
            native_ref=None,
            coarse_volume_hu=coarse,
            organ_panel=None,
            ceiling_spec=ceiling,
            panel_size=32,
        )

        released_tags: List[str] = []

        def _mock_generate(pairs: Any, prompt_text: str, ctx: Any) -> str:
            if "Candidate ID: nod_v" in prompt_text:
                return json.dumps(
                    {
                        "verdict": "VERIFIED_FINDING",
                        "artifact_subtype": None,
                        "diameter_mm": 777.0,
                        "clinical_description": "Solid nodule distinct from adjacent bronchovascular bundle.",
                    }
                )
            if "Candidate ID: nod_a" in prompt_text:
                return json.dumps(
                    {
                        "verdict": "LIKELY_ARTIFACT",
                        "artifact_subtype": "pulmonary_vessel",
                        "clinical_description": "Tubular branching pulmonary vessel in cross-section.",
                    }
                )
            if "Candidate ID: hep_m" in prompt_text:
                return "not valid json at all"
            return "Regional unsegmented review notes for radiologist awareness."

        uta = [
            UnableToAssessFlag(
                region="thorax_breast_axilla",
                reason_code="UNSEGMENTED_ANATOMY",
                detail="Axillary/mediastinal lymph node detector weights unavailable.",
                affected_findings=("axillary_lymph_nodes",),
            )
        ]
        vlm = MedGemma2VLM(profile="colab_t4", mode="cap", max_soft_tokens=70)
        out = vlm.run_regional_verification_passes(
            regional_packages=packages,
            unable_to_assess=uta,
            clinical_indication="Oncology staging",
            generate_fn=_mock_generate,
            memory_release_cb=released_tags.append,
        )

        self.assertEqual(out["status"], "COMPLETED")
        by_id = out["verifications_by_id"]
        self.assertEqual(by_id["nod_v"]["verifier_status"], "VERIFIED_FINDING")
        self.assertEqual(by_id["nod_a"]["verifier_status"], "LIKELY_ARTIFACT")
        self.assertEqual(by_id["nod_a"]["artifact_subtype"], "pulmonary_vessel")
        self.assertEqual(by_id["hep_m"]["verifier_status"], "INDETERMINATE")
        self.assertEqual(c_nod.max_3d_diameter_mm, 9.2)

        # Fallback review triggered on thorax (UnableToAssessFlag) and pelvis (0 candidates)
        fb_by_reg = {f["region"]: f for f in out["regional_fallback_reviews"]}
        self.assertIn("thorax_breast_axilla", fb_by_reg)
        self.assertEqual(fb_by_reg["thorax_breast_axilla"]["review_mode"], "REGIONAL_FALLBACK_UNSEGMENTED_REVIEW")
        self.assertFalse(fb_by_reg["thorax_breast_axilla"]["detector_confirmed"])
        self.assertIn("UNSEGMENTED_ANATOMY", fb_by_reg["thorax_breast_axilla"]["triggered_by_unable_reasons"])
        self.assertIn("pelvis_bones", fb_by_reg)
        self.assertFalse(fb_by_reg["pelvis_bones"]["detector_confirmed"])

        self.assertEqual(
            released_tags,
            [
                "after_vlm_region_thorax_breast_axilla",
                "after_vlm_region_abdomen",
                "after_vlm_region_pelvis_bones",
            ],
        )

    def test_input_gate_unable_to_assess_derivation(self) -> None:
        meta_thick_cap = {
            "Modality": "CT",
            "BodyPartExamined": "CHEST ABDOMEN PELVIS",
            "SeriesDescription": "CAP Axial 4mm Venous",
            "ImageType": "ORIGINAL\\PRIMARY\\AXIAL",
            "SliceThickness": 4.0,
            "ContrastBolusAgent": "Iohexol",
            "slice_count": 80,
        }
        ood_cap = validate_study_input(module="cap", dicom_metadata=meta_thick_cap)
        self.assertTrue(ood_cap.passed)
        flags_cap = derive_input_gate_unable_flags(ood_cap, module="cap", spacing_mm=(0.8, 0.8, 4.0))
        self.assertTrue(any(f.reason_code == "LOW_SLICE_RESOLUTION" for f in flags_cap))

        meta_nc_abd = {
            "Modality": "CT",
            "BodyPartExamined": "ABDOMEN",
            "SeriesDescription": "Abdomen Non-Contrast Plain",
            "ImageType": "ORIGINAL\\PRIMARY\\AXIAL",
            "SliceThickness": 2.0,
            "ContrastBolusAgent": "",
            "slice_count": 80,
        }
        ood_abd = validate_study_input(module="abdomen", dicom_metadata=meta_nc_abd)
        self.assertTrue(ood_abd.passed)
        flags_abd = derive_input_gate_unable_flags(ood_abd, module="abdomen", spacing_mm=(0.8, 0.8, 2.0))
        self.assertTrue(any(f.reason_code == "CONTRAST_PHASE_INCOMPATIBLE" for f in flags_abd))

    def test_kv_cache_profiler_dry_run_and_ceiling_update(self) -> None:
        report = run_kv_cache_profile_sweep(
            profile="colab_t4",
            slice_counts=(24, 48, 64, 96, 128, 150, 192, 240),
            soft_tokens=(70, 140),
            dry_run=True,
            simulate_vram_gb=15.0,
        )
        self.assertEqual(report["mode"], "dry_run_analytic")
        self.assertEqual(report["slice_counts_tested"], [24, 48, 64, 96, 128, 150, 192, 240])
        self.assertEqual(report["soft_tokens_tested"], [70, 140])
        statuses = {r["status"] for r in report["results"]}
        self.assertIn("OK", statuses)
        self.assertIn("OOM_CAUGHT", statuses)
        self.assertGreater(report["safe_max_slices_by_tokens"]["70"], 0)
        self.assertGreaterEqual(
            report["safe_max_slices_by_tokens"]["70"],
            report["safe_max_slices_by_tokens"]["140"],
        )

        with tempfile.TemporaryDirectory() as tmp:
            target_cfg = Path(tmp) / "vlm_ceilings.json"
            target_cfg.write_text(
                (PROJECT_ROOT / "config" / "vlm_ceilings.json").read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            updated = update_vlm_ceilings_file(report, ceilings_path=target_cfg)
            self.assertEqual(
                updated["profiles"]["colab_t4"]["soft_tokens"]["70"]["max_slices_per_pass"],
                report["safe_max_slices_by_tokens"]["70"],
            )
            self.assertEqual(updated["calibration_source"], "dry_run_analytic")
            self.assertIsNotNone(updated["last_profiled_utc"])


if __name__ == "__main__":
    unittest.main()
