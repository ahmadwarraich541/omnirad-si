"""
OmniRad SI v4.0 Sprint 2 Unit & Integration Tests (`tests/test_v40_sprint2.py`).

Verifies:
  1. TotalSegmentator `ALLOWED_TOTALSEG_TASKS == {"total", "breasts"}` allowlist & auto-triggering.
  2. Graceful `UnableToAssessFlag` emission when TotalSegmentator `breasts` / MONAI lung nodule
     bundle / lymph node plugin weights are unavailable.
  3. `MonaiLungNodule3DDetector` crops strictly from the native-resolution memmap (`coarse_to_native_bbox`
     + `extract_native_roi_crop`), maps boxes back to native + coarse space, computes exact native HU
     statistics, and triggers memory-release handoff in `finally:`.
  4. Unified detector queue (`hu`, `lung_nodule`, `lymph_node`) emits standardized `CandidateFinding`
     objects tagged across `thorax_breast_axilla` (lung + breast), `abdomen`, and `pelvis_bones`.
  5. Sprint 2 CLI flags (`--enable-breasts`, `--disable-breasts`, `--detectors`).
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.profiles import route_clinical_module
from pipeline.adapters.totalsegmentator_adapter import (
    ALLOWED_TOTALSEG_TASKS,
    TotalSegmentatorAdapter,
    segment_breasts_subtask,
    should_enable_breasts_subtask,
    validate_totalsegmentator_task,
)
from pipeline.detectors import (
    DeterministicHUCandidateDetector,
    LymphNode3DDetectorPlugin,
    MonaiLungNodule3DDetector,
    run_unified_detector_queue,
)
from pipeline.ingest_preprocess import cleanup_native_cache, write_native_hu_memmap
from pipeline.run_end_to_end import _build_arg_parser
from pipeline.schemas import CandidateFinding
from pipeline.segment_measure import REGION_PATHOLOGY_PANELS, compute_organ_coarse_bbox


class TestV40Sprint2BreastsAndAllowlist(unittest.TestCase):
    def test_totalseg_allowlist_and_auto_trigger(self) -> None:
        self.assertEqual(ALLOWED_TOTALSEG_TASKS, frozenset({"total", "breasts"}))
        self.assertEqual(validate_totalsegmentator_task("total"), "total")
        self.assertEqual(validate_totalsegmentator_task("breasts"), "breasts")
        with self.assertRaises(PermissionError):
            validate_totalsegmentator_task("tissue_types")
        with self.assertRaises(PermissionError):
            validate_totalsegmentator_task("heartchambers_highres")

        self.assertTrue(should_enable_breasts_subtask("cap"))
        self.assertTrue(should_enable_breasts_subtask("abdomen", clinical_indication="CA breast staging CT"))
        self.assertTrue(should_enable_breasts_subtask("abdomen", region="thorax_breast_axilla"))
        self.assertFalse(should_enable_breasts_subtask("abdomen", clinical_indication="Evaluate fatty liver"))
        self.assertFalse(should_enable_breasts_subtask("head_ich", clinical_indication="breast cancer mets"))
        self.assertFalse(should_enable_breasts_subtask("cap", enable_breasts_override=False))
        self.assertTrue(should_enable_breasts_subtask("abdomen", enable_breasts_override=True))

        cap_route = route_clinical_module("cap", "hospital_24gb")
        self.assertTrue(cap_route["totalseg_breasts"])
        self.assertTrue(cap_route["monai_lung_nodule_detector"])
        self.assertIn("thorax_breast_axilla", REGION_PATHOLOGY_PANELS)
        self.assertIn("pelvis_bones", REGION_PATHOLOGY_PANELS)

    def test_breasts_subtask_graceful_unable_to_assess_when_uninstalled(self) -> None:
        orig_check = TotalSegmentatorAdapter.is_installed
        TotalSegmentatorAdapter.is_installed = staticmethod(lambda: False)
        try:
            with tempfile.TemporaryDirectory(dir=r"E:\antigravity\.omnirad_temp") as td:
                atlas, info = segment_breasts_subtask(
                    input_nifti_path=Path(td) / "dummy.nii.gz",
                    output_path=Path(td) / "breasts_out",
                    existing_canonical_atlas=None,
                    weights_dir=Path(td) / "ts_home",
                )
                self.assertIsNone(atlas)
                self.assertEqual(info["status"], "SKIPPED_NOT_INSTALLED")
                self.assertIsNotNone(info["unable_to_assess"])
                self.assertEqual(info["unable_to_assess"]["region"], "thorax_breast_axilla")
                self.assertEqual(info["unable_to_assess"]["reason_code"], "MODEL_WEIGHTS_UNAVAILABLE")
        finally:
            TotalSegmentatorAdapter.is_installed = orig_check


class TestV40Sprint2NativeDetectorsAndUnifiedQueue(unittest.TestCase):
    def test_monai_lung_nodule_native_crop_and_unable_states(self) -> None:
        # Native grid: 24x24x16 at 1.0x1.0x1.0 mm; Coarse grid: 12x12x8 at 2.0x2.0x2.0 mm
        nat_nx, nat_ny, nat_nz = 24, 24, 16
        nat_hu = [[[-820.0 for _ in range(nat_nz)] for _ in range(nat_ny)] for _ in range(nat_nx)]
        # Small 4x4x3 mm solid-range right lung nodule at native x=[14..17], y=[10..13], z=[6..8]
        for x in range(14, 18):
            for y in range(10, 14):
                for z in range(6, 9):
                    nat_hu[x][y][z] = -120.0
        nat_aff = (
            (-1.0, 0.0, 0.0, 100.0),
            (0.0, -1.0, 0.0, 100.0),
            (0.0, 0.0, 1.0, 0.0),
            (0.0, 0.0, 0.0, 1.0),
        )
        crs_aff = (
            (-2.0, 0.0, 0.0, 100.0),
            (0.0, -2.0, 0.0, 100.0),
            (0.0, 0.0, 2.0, 0.0),
            (0.0, 0.0, 0.0, 1.0),
        )
        crs_atlas = [[[0 for _ in range(8)] for _ in range(12)] for _ in range(12)]
        # Right lung (id=11) occupies coarse x=[6..10], y=[3..8], z=[2..6]
        for x in range(6, 11):
            for y in range(3, 9):
                for z in range(2, 7):
                    crs_atlas[x][y][z] = 11

        self.assertEqual(compute_organ_coarse_bbox(crs_atlas, (11, 12)), (6, 10, 3, 8, 2, 6))

        with tempfile.TemporaryDirectory(dir=r"E:\antigravity\.omnirad_temp") as td:
            ref = write_native_hu_memmap(
                volume_hu=nat_hu,
                spacing_mm=(1.0, 1.0, 1.0),
                affine_4x4=nat_aff,
                cache_dir=td,
                series_uid="1.2.3.4.99",
            )
            try:
                # 1. Missing weights -> explicit UNABLE_TO_ASSESS
                det_missing = MonaiLungNodule3DDetector(bundle_dir=Path(td) / "nonexistent_bundle", pad_mm=2.0)
                out_missing = det_missing.detect(ref, crs_atlas, crs_aff, (12, 12, 8))
                self.assertEqual(out_missing.status, "UNABLE_TO_ASSESS")
                self.assertEqual(out_missing.unable_flags[0].reason_code, "MODEL_WEIGHTS_UNAVAILABLE")

                # 2. Out-of-FOV (no lungs in atlas) -> OUT_OF_FOV flag
                empty_atlas = [[[0 for _ in range(8)] for _ in range(12)] for _ in range(12)]
                out_oof = det_missing.detect(ref, empty_atlas, crs_aff, (12, 12, 8))
                self.assertEqual(out_oof.unable_flags[0].reason_code, "OUT_OF_FOV")

                # 3. Missing native memmap -> LOW_SLICE_RESOLUTION flag
                out_nonat = det_missing.detect(None, crs_atlas, crs_aff, (12, 12, 8))
                self.assertEqual(out_nonat.unable_flags[0].reason_code, "LOW_SLICE_RESOLUTION")

                # 4. Injected native-crop runner verifying coordinate mapping, HU, & memory release callback
                release_tags: List[str] = []
                observed_crop_shapes: List[Tuple[int, int, int]] = []

                def _fake_retinanet(crop_hu: Any, spacing: Tuple[float, float, float]) -> List[Dict[str, Any]]:
                    observed_crop_shapes.append((len(crop_hu), len(crop_hu[0]), len(crop_hu[0][0])))
                    # Crop x starts at coarse 6*2 - pad 2 = 10 -> local x=[4..7] maps to native [14..17]
                    # Crop y starts at coarse 3*2 - pad 2 = 4  -> local y=[6..9] maps to native [10..13]
                    # Crop z starts at coarse 2*2 - pad 2 = 2  -> local z=[4..6] maps to native [6..8]
                    return [{"bbox_xyz_local": (4, 7, 6, 9, 4, 6), "score": 0.84, "label": "lung_nodule"}]

                det_ok = MonaiLungNodule3DDetector(pad_mm=2.0, infer_crop_fn=_fake_retinanet)
                out_ok = det_ok.detect(
                    native_ref=ref,
                    organ_label_map_coarse=crs_atlas,
                    coarse_affine=crs_aff,
                    coarse_shape_xyz=(12, 12, 8),
                    memory_release_cb=release_tags.append,
                )
                self.assertEqual(out_ok.status, "COMPLETED")
                self.assertEqual(len(out_ok.candidates), 1)
                self.assertIn("after_monai_lung_nodule_ct_detection", release_tags)
                # Confirm it ran strictly on a native-resolution crop, NOT the 12x12x8 coarse atlas
                self.assertGreater(observed_crop_shapes[0][0], 12)
                cand = out_ok.candidates[0]
                self.assertEqual(cand.region, "thorax_breast_axilla")
                self.assertEqual(cand.bbox_xyz_native, (14, 17, 10, 13, 6, 8))
                self.assertIsNotNone(cand.bbox_xyz_coarse)
                self.assertAlmostEqual(cand.mean_hu or 0.0, -120.0, delta=0.1)
                self.assertEqual(cand.calibrated_confidence.status, "UNCALIBRATED")
                self.assertEqual(cand.calibrated_confidence.calibration_sample_n, 0)
            finally:
                cleanup_native_cache(ref)

    def test_unified_queue_tags_all_regions_and_cli_flags(self) -> None:
        # Coarse 12x12x8 volume with left breast (id=19) containing a soft-tissue mass (45 HU)
        crs_hu = [[[-90.0 for _ in range(8)] for _ in range(12)] for _ in range(12)]
        crs_atlas = [[[0 for _ in range(8)] for _ in range(12)] for _ in range(12)]
        for x in range(1, 5):
            for y in range(1, 5):
                for z in range(2, 6):
                    crs_atlas[x][y][z] = 19
        crs_hu[2][2][3] = 45.0
        crs_hu[3][2][3] = 48.0

        organ_panel = {
            "detected_contrast_phase": "portal_venous / venous",
            "organs": {"breast_left": {"volume_cc": 512.0}, "liver": {"volume_cc": 1450.0}},
            "hepatic_mass_findings": [
                {
                    "finding_name": "focal hepatic mass",
                    "subregion": "right hepatic lobe (mid-parenchyma)",
                    "max_3d_diameter_mm": 38.0,
                    "volume_cc": 22.0,
                    "mean_hu": 42.0,
                    "slice_index": 4,
                    "bbox_xyz": [6, 9, 4, 7, 3, 5],
                    "centroid_voxel": [7.5, 5.5, 4.0],
                }
            ],
            "bone_screen_flags": [
                {"organ": "sacrum", "peak_hu": 780.0, "slice_index": 1, "detail": "Sclerotic focus."}
            ],
        }
        with tempfile.TemporaryDirectory(dir=r"E:\antigravity\.omnirad_temp") as td:
            out_json = Path(td) / "v4_candidates.json"
            ln_plugin = LymphNode3DDetectorPlugin()
            payload = run_unified_detector_queue(
                detectors=[ln_plugin, DeterministicHUCandidateDetector()],
                native_ref=None,
                organ_label_map_coarse=crs_atlas,
                coarse_shape_xyz=(12, 12, 8),
                context={
                    "module": "cap",
                    "series_uid": "1.2.840.TEST",
                    "organ_panel": organ_panel,
                    "volume_hu_coarse": crs_hu,
                    "coarse_spacing_mm": (2.0, 2.0, 2.0),
                },
                output_json_path=out_json,
            )
            self.assertTrue(out_json.is_file())
            parsed = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertGreaterEqual(parsed["candidate_count"], 2)
            regions = {c["region"] for c in parsed["candidates"]}
            self.assertIn("abdomen", regions)
            self.assertIn("pelvis_bones", regions)
            # Verify LymphNode3DDetectorPlugin surfaced UNABLE_TO_ASSESS gracefully
            self.assertTrue(any(u["region"] == "thorax_breast_axilla" for u in parsed["unable_to_assess"]))
            for c_dict in parsed["candidates"]:
                CandidateFinding.from_dict(c_dict)

        parser = _build_arg_parser()
        args = parser.parse_args(["--input", "s.nii.gz", "--module", "cap", "--disable-breasts", "--detectors", "hu,lung_nodule"])
        self.assertFalse(args.enable_breasts)
        self.assertEqual(args.detectors, "hu,lung_nodule")


if __name__ == "__main__":
    unittest.main(verbosity=2)
