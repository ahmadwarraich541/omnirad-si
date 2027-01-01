"""
OmniRad SI v4.0 Sprint 1 Unit & Smoke Tests (`tests/test_v40_sprint1.py`).

Verifies:
  1. Core v4.0 schemas round-trip serialization & validation (`pipeline/schemas.py`).
  2. Exact 4x4 spatial affine coordinate bijection (native 0.625x0.625x1.0 <-> coarse 2.0 mm).
  3. Disk-backed float32 `.f32.mmap` native volume write + padded ROI crop + zero Windows lock.
  4. Cloud-synced path guard (`G:\\`, `My Drive`, `OneDrive`, `Dropbox`, `iCloud`).
  5. `managed_native_cache` `try...finally` cleanup on crash + `colab_t4` mandatory cleanup
     vs. `hospital_24gb` `--keep-native-cache` opt-in retention.
  6. Synced V2 `--module cap` routing + Sprint 1 CLI flags + `release_memory` / external
     `enforce_numeric_guard` invariant preservation.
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

from config.profiles import get_compute_profile, route_clinical_module
from pipeline.ingest_preprocess import (
    cleanup_native_cache,
    extract_native_roi_crop,
    is_cloud_synced_path,
    managed_native_cache,
    resolve_native_cache_dir,
    write_native_hu_memmap,
)
from pipeline.run_end_to_end import _build_arg_parser
from pipeline.schemas import (
    CalibratedConfidence,
    CandidateFinding,
    CandidateVerificationResult,
    EvidenceGateResult,
    EvidenceLink,
    EvidenceLinkedSentence,
    NativeVolumeRef,
    UnableToAssessFlag,
    coarse_to_native_bbox,
    coarse_to_native_voxel,
    invert_affine_4x4,
    native_to_coarse_bbox,
    native_to_coarse_voxel,
)


class TestV40CoreSchemasAndAffine(unittest.TestCase):
    def test_schema_round_trip_and_calibration_defaults(self) -> None:
        cal = CalibratedConfidence(raw_score=0.73)
        self.assertEqual(cal.status, "UNCALIBRATED")
        self.assertEqual(cal.calibration_sample_n, 0)
        self.assertIsNone(cal.calibrated_probability)
        self.assertEqual(CalibratedConfidence.from_dict(cal.to_dict()), cal)

        with self.assertRaises(ValueError):
            CalibratedConfidence(raw_score=0.8, calibrated_probability=0.8, status="CALIBRATED", calibration_sample_n=0)

        with self.assertRaises(ValueError):
            UnableToAssessFlag(region="breasts", reason_code="MADE_UP_CODE", detail="bad")

        uta = UnableToAssessFlag(
            region="breasts",
            reason_code="UNSEGMENTED_ANATOMY",
            detail="Breast subtask not enabled for this run.",
            mitigation_note="Pass --enable-breasts on CAP studies.",
        )
        self.assertEqual(UnableToAssessFlag.from_dict(uta.to_dict()), uta)

        cand = CandidateFinding(
            finding_id="thorax_lung_nodule_z44_1",
            region="thorax_breast_axilla",
            series_uid="1.2.840.113619.2.1",
            source_detector="monai_lung_nodule_ct_detection",
            finding_type="lung nodule",
            anatomical_location="right upper lobe",
            bbox_xyz_coarse=(4, 8, 5, 9, 10, 14),
            bbox_xyz_native=(12, 24, 16, 28, 20, 28),
            centroid_xyz_native=(18.0, 22.0, 24.0),
            peak_z_native=24,
            peak_z_coarse=12,
            max_3d_diameter_mm=7.5,
            axis_dimensions_mm=(7.5, 6.2, 5.9),
            volume_cc=0.22,
            mean_hu=-180.0,
            std_hu=42.0,
            hu_delta_vs_parenchyma=620.0,
            mask_id="mask_lung_nodule_1",
            raw_score=0.73,
            calibrated_confidence=cal,
        )
        cand_rt = CandidateFinding.from_dict(json.loads(json.dumps(cand.to_dict())))
        self.assertEqual(cand_rt, cand)

        ver = CandidateVerificationResult(
            finding_id=cand.finding_id,
            verifier_model_id="google/medgemma-2-E4B-it",
            verifier_status="VERIFIED_FINDING",
            artifact_subtype=None,
            clinical_description="Part-solid right upper lobe nodule.",
            slice_indices_inspected=(22, 23, 24, 25, 26),
            tokens_per_slice=70,
        )
        self.assertEqual(CandidateVerificationResult.from_dict(ver.to_dict()), ver)

        elink = EvidenceLink(
            finding_id=cand.finding_id,
            region=cand.region,
            series_uid=cand.series_uid,
            z_slice=24,
            mask_id=cand.mask_id,
            measurement_value=7.5,
            measurement_unit="mm",
            mean_hu=-180.0,
            source_detector=cand.source_detector,
            verifier_status=ver.verifier_status,
            calibrated_confidence=None,
        )
        sent = EvidenceLinkedSentence(
            sentence_id="s1",
            section="thorax_breast_axilla",
            text="A 7.5 mm right upper lobe nodule is present.",
            evidence_links=(elink,),
        )
        q_sent = EvidenceLinkedSentence(
            sentence_id="s2",
            section="abdomen",
            text="Possible subtle adrenal thickening.",
            evidence_links=(),
            quarantined=True,
            quarantine_reason="Missing EvidenceLink",
        )
        gate = EvidenceGateResult(
            passed=False,
            verified_sentences=(sent,),
            unverified_vlm_notes=(q_sent,),
            dropped_count=0,
            quarantined_count=1,
            violation_reasons=("s2 missing valid EvidenceLink",),
        )
        self.assertEqual(EvidenceGateResult.from_dict(json.loads(json.dumps(gate.to_dict()))), gate)

    def test_affine_4x4_coordinate_bijection(self) -> None:
        native_aff = (
            (-0.625, 0.0, 0.0, 160.0),
            (0.0, -0.625, 0.0, 180.0),
            (0.0, 0.0, 1.0, -250.0),
            (0.0, 0.0, 0.0, 1.0),
        )
        coarse_aff = (
            (-2.0, 0.0, 0.0, 160.0),
            (0.0, -2.0, 0.0, 180.0),
            (0.0, 0.0, 2.0, -250.0),
            (0.0, 0.0, 0.0, 1.0),
        )
        inv = invert_affine_4x4(native_aff)
        self.assertAlmostEqual(inv[0][0], -1.6, places=6)
        self.assertAlmostEqual(inv[2][2], 1.0, places=6)

        v_nat = (64.0, 32.0, 100.0)
        v_crs = native_to_coarse_voxel(v_nat, native_aff, coarse_aff)
        v_back = coarse_to_native_voxel(v_crs, coarse_aff, native_aff)
        for a, b in zip(v_nat, v_back):
            self.assertAlmostEqual(a, b, places=5)

        bbox_crs = (10, 15, 20, 24, 30, 40)
        bbox_nat = coarse_to_native_bbox(
            bbox_crs, coarse_aff, native_aff, native_shape_xyz=(256, 256, 200), pad_mm=2.5
        )
        self.assertLessEqual(bbox_nat[0], 32 - 4)
        self.assertGreaterEqual(bbox_nat[1], 48 + 4)
        self.assertLessEqual(bbox_nat[4], 60 - 2)
        self.assertGreaterEqual(bbox_nat[5], 80 + 2)
        bbox_back = native_to_coarse_bbox(bbox_nat, native_aff, coarse_aff, coarse_shape_xyz=(80, 80, 100))
        self.assertLessEqual(bbox_back[0], bbox_crs[0])
        self.assertGreaterEqual(bbox_back[1], bbox_crs[1])


class TestV40DualResolutionMemmapAndCache(unittest.TestCase):
    def test_cloud_path_guard_and_try_finally_cleanup(self) -> None:
        self.assertTrue(is_cloud_synced_path(r"G:\My Drive\radiology-ai-workflow\tmp"))
        self.assertTrue(is_cloud_synced_path("/content/drive/MyDrive/omnirad_cache"))
        self.assertTrue(is_cloud_synced_path(r"C:\Users\u\OneDrive\cache"))
        self.assertTrue(is_cloud_synced_path("/home/u/Dropbox/cache"))
        self.assertFalse(is_cloud_synced_path(r"E:\antigravity\.omnirad_temp"))

        with self.assertRaises(ValueError):
            resolve_native_cache_dir(temp_dir=r"G:\My Drive\bad_cache")

        with tempfile.TemporaryDirectory(dir=r"E:\antigravity\.omnirad_temp") as base_tmp:
            # Crash inside colab_t4 -> MUST delete native_cache even if keep_native_cache=True
            leaked_path: Path | None = None
            with self.assertRaises(RuntimeError):
                with managed_native_cache(
                    temp_dir=base_tmp,
                    run_tag="crash_t4",
                    profile="colab_t4",
                    keep_native_cache=True,
                ) as cdir:
                    leaked_path = cdir
                    (cdir / "dummy.f32.mmap").write_bytes(b"\x00" * 64)
                    raise RuntimeError("simulated OOM crash")
            self.assertIsNotNone(leaked_path)
            self.assertFalse(leaked_path.exists())

            # Normal exit on hospital_24gb with keep_native_cache=True -> MUST retain
            kept_path: Path | None = None
            with managed_native_cache(
                temp_dir=base_tmp,
                run_tag="keep_24gb",
                profile="hospital_24gb",
                keep_native_cache=True,
            ) as cdir:
                kept_path = cdir
                (cdir / "dummy.f32.mmap").write_bytes(b"\x01" * 64)
            self.assertIsNotNone(kept_path)
            self.assertTrue(kept_path.exists())
            self.assertTrue(cleanup_native_cache(kept_path))
            self.assertFalse(kept_path.exists())

    def test_native_f32_memmap_write_and_roi_crop_exactness(self) -> None:
        nx, ny, nz = 12, 10, 8
        vol_hu = [
            [[float(x * 100 + y * 10 + z - 500) for z in range(nz)] for y in range(ny)]
            for x in range(nx)
        ]
        # Place a distinct sub-millimeter HU nodule marker at (6, 5, 4)
        vol_hu[6][5][4] = -142.5
        native_aff = (
            (-0.625, 0.0, 0.0, 50.0),
            (0.0, -0.625, 0.0, 40.0),
            (0.0, 0.0, 1.0, -10.0),
            (0.0, 0.0, 0.0, 1.0),
        )
        with tempfile.TemporaryDirectory(dir=r"E:\antigravity\.omnirad_temp") as base_tmp:
            cdir = resolve_native_cache_dir(temp_dir=base_tmp, run_tag="mmap_test")
            ref = write_native_hu_memmap(
                volume_hu=vol_hu,
                spacing_mm=(0.625, 0.625, 1.0),
                affine_4x4=native_aff,
                cache_dir=cdir,
                series_uid="1.2.3.4.5",
                contrast_phase="portal_venous",
            )
            self.assertIsInstance(ref, NativeVolumeRef)
            self.assertEqual(ref.shape_xyz, (nx, ny, nz))
            self.assertEqual(ref.size_bytes, nx * ny * nz * 4)
            self.assertEqual(NativeVolumeRef.from_dict(ref.to_dict()), ref)

            crop = extract_native_roi_crop(ref, bbox_xyz_native=(5, 7, 4, 6, 3, 5), pad_mm=0.625)
            self.assertEqual(crop["crop_bbox_xyz"], (4, 8, 3, 7, 2, 6))
            self.assertEqual(crop["crop_shape_xyz"], (5, 5, 5))
            # Marker (6,5,4) sits at local index (6-4, 5-3, 4-2) = (2, 2, 2)
            self.assertAlmostEqual(float(crop["crop_hu"][2][2][2]), -142.5, places=4)
            self.assertTrue(cleanup_native_cache(ref))
            self.assertFalse(Path(ref.memmap_path).exists())


class TestV40Sprint1ProfilesCLIAndInvariants(unittest.TestCase):
    def test_profiles_cap_routing_and_cli_flags(self) -> None:
        t4 = get_compute_profile("colab_t4")
        h24 = get_compute_profile("hospital_24gb")
        self.assertEqual(t4.coarse_atlas_spacing_mm, 2.0)
        self.assertTrue(t4.enable_dual_resolution)
        self.assertTrue(t4.auto_clean_native_cache)
        self.assertEqual(h24.coarse_atlas_spacing_mm, 2.0)
        self.assertTrue(h24.enable_dual_resolution)

        cap_route = route_clinical_module("cap", "colab_t4")
        self.assertEqual(cap_route["module"], "cap")
        self.assertEqual(cap_route["medgemma2_mode"], "cap")

        parser = _build_arg_parser()
        args = parser.parse_args(
            [
                "--input",
                "dummy.nii.gz",
                "--module",
                "cap",
                "--profile",
                "hospital_24gb",
                "--temp-dir",
                r"E:\antigravity\.omnirad_temp",
                "--keep-native-cache",
            ]
        )
        self.assertEqual(args.module, "cap")
        self.assertEqual(args.temp_dir, r"E:\antigravity\.omnirad_temp")
        self.assertTrue(args.keep_native_cache)
        self.assertFalse(args.disable_dual_res)

    def test_memory_handoff_and_external_numeric_guard_invariants(self) -> None:
        run_src = (PROJECT_ROOT / "pipeline" / "run_end_to_end.py").read_text(encoding="utf-8")
        self.assertIn("managed_native_cache(", run_src)
        self.assertIn("prepare_dual_resolution_volume(", run_src)
        self.assertIn("release_memory(", run_src)
        self.assertIn("enforce_numeric_guard(", run_src)


if __name__ == "__main__":
    unittest.main(verbosity=2)
