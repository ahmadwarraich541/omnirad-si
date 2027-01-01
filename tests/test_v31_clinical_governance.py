"""
Offline CPU Unit Tests for Radiology AI Clinical Co-Pilot v3.1 Governance (`tests/test_v31_clinical_governance.py`).

Verifies all v3.1 clinical safety, commercial-clean, and regulatory traceability controls
using deterministic Python/stdlib fixtures (zero GPU weights or external ML deps required):
  1. Hard Pre-Inference OOD Input Gate (`head_ich` kernel/contrast/age/slice/thickness/modality & `abdomen`)
  2. Deterministic Numeric Guard (`verify_report_numbers` & `enforce_numeric_guard`)
  3. Isolated AST-Whitelisted Python Formula Sandbox (`run_sandboxed_calculation`)
  4. Static Commercial-Clean Expulsion Audit (zero expelled strings across `pipeline/`, `ui/`, `config/`)
  5. QMS Immutable Audit Trail (`qms_audit_log.jsonl`, SQLite `qms_registry.db`, MONAI Label queue)
  6. TotalSegmentator Apache-2.0 `task='total'` lock
  7. Module 1 Head CT 3-Window RGB Slicer & Commercial Profile Router (`colab_t4`, `hospital_24gb`)
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import load_config
from config.profiles import get_compute_profile, route_3d_vlm_models, route_clinical_module
from pipeline.adapters.totalsegmentator_adapter import TotalSegmentatorAdapter, validate_totalsegmentator_task
from pipeline.audit_logger import QMSAuditLogger, compute_model_checksum
from pipeline.hu_biomarkers import extract_multi_organ_biomarker_panel
from pipeline.input_gate import validate_study_input
from pipeline.lesion_analysis import classify_parenchyma_relative_attenuation, compute_subregion_from_bbox
from pipeline.multi_series_engine import build_resampled_affine, load_and_coregister_secondary_series
from pipeline.numeric_guard import (
    enforce_numeric_guard,
    run_sandboxed_calculation,
    verify_report_numbers,
)
from pipeline.report_drafter import (
    build_rsna_findings_by_system,
    build_verified_impression,
    normalize_organ_measurements,
    synthesize_differential_diagnoses,
    validate_structured_report_dict,
)
from pipeline.report_exporter import (
    build_draft_report_html,
    generate_finding_visual_gallery,
    select_ct_window_for_finding,
)
from pipeline.run_end_to_end import compute_abdomen_triage_priority, release_memory
from pipeline.stage1_anatomy import run_stage1_anatomy
from pipeline.stage2_detection import run_stage2_detection
from pipeline.stage3_segmentation import run_stage3_segmentation
from pipeline.stage4_classification import run_stage4_classification
from pipeline.vlm.medgemma2_vlm import (
    MedGemma2VLM,
    _log_medgemma2_loaded_memory,
    encode_abdomen_ct_slice_medgemma2_rgb,
    encode_head_ct_slice_medgemma2_rgb,
    install_vision_tower_microbatching,
    offload_unused_audio_tower,
    select_prioritized_z_indices,
    select_vision_chunk_size,
)
from pipeline.vlm.pillar0_adapter import compute_head_ich_triage_priority


def _valid_head_ncct_meta(**overrides: Any) -> Dict[str, Any]:
    meta: Dict[str, Any] = {
        "Modality": "CT",
        "BodyPartExamined": "HEAD",
        "SeriesDescription": "Head Axial 2.5mm Hr40 Plain",
        "ConvolutionKernel": "Hr40",
        "ImageType": "ORIGINAL\\PRIMARY\\AXIAL",
        "SliceThickness": 2.5,
        "PixelSpacing": [0.45, 0.45],
        "ImageOrientationPatient": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        "ContrastBolusAgent": "",
        "PatientAge": "054Y",
        "slice_count": 40,
    }
    meta.update(overrides)
    return meta


def _valid_abdomen_ct_meta(**overrides: Any) -> Dict[str, Any]:
    meta: Dict[str, Any] = {
        "Modality": "CT",
        "BodyPartExamined": "ABDOMEN",
        "SeriesDescription": "Abdomen Portal Venous 2.0mm",
        "ConvolutionKernel": "Br40",
        "ImageType": "ORIGINAL\\PRIMARY\\AXIAL",
        "SliceThickness": 2.0,
        "PixelSpacing": [0.75, 0.75],
        "ImageOrientationPatient": [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        "PatientAge": "049Y",
        "slice_count": 120,
    }
    meta.update(overrides)
    return meta


class TestOODInputGate(unittest.TestCase):
    def test_head_ich_accepts_valid_adult_ncct_hr40(self) -> None:
        # Pure-Python 3D HU grid with normal parenchyma (~35 HU) and venous sinus (~55 HU)
        vol = [[[35.0, 55.0], [32.0, 38.0]], [[36.0, 52.0], [34.0, 37.0]]]
        res = validate_study_input("head_ich", _valid_head_ncct_meta(), volume_hu=vol)
        self.assertTrue(res.passed, msg=f"Expected PASSED, got {res.ood_reasons}")
        self.assertEqual(res.status, "PASSED")
        self.assertEqual(res.ood_reasons, [])

    def test_head_ich_rejects_sharp_bone_kernel_hr60(self) -> None:
        res = validate_study_input("head_ich", _valid_head_ncct_meta(ConvolutionKernel="Hr60"))
        self.assertFalse(res.passed)
        self.assertEqual(res.status, "REJECTED_OOD")
        self.assertTrue(any("Hr60" in r or "kernel" in r.lower() for r in res.ood_reasons))

    def test_head_ich_rejects_mri_modality(self) -> None:
        res = validate_study_input("head_ich", _valid_head_ncct_meta(Modality="MR"))
        self.assertFalse(res.passed)
        self.assertEqual(res.status, "REJECTED_OOD")
        self.assertTrue(any("Modality" in r for r in res.ood_reasons))

    def test_head_ich_rejects_scout_and_low_slice_count(self) -> None:
        res_scout = validate_study_input(
            "head_ich", _valid_head_ncct_meta(SeriesDescription="Topogram 0.6 Tr20", slice_count=1)
        )
        self.assertFalse(res_scout.passed)
        self.assertEqual(res_scout.status, "REJECTED_OOD")

        res_thin = validate_study_input("head_ich", _valid_head_ncct_meta(slice_count=8))
        self.assertFalse(res_thin.passed)
        self.assertEqual(res_thin.status, "REJECTED_OOD")

    def test_head_ich_rejects_excessive_slice_thickness(self) -> None:
        res = validate_study_input("head_ich", _valid_head_ncct_meta(SliceThickness=7.5))
        self.assertFalse(res.passed)
        self.assertEqual(res.status, "REJECTED_OOD")
        self.assertTrue(any("thickness" in r.lower() for r in res.ood_reasons))

    def test_head_ich_rejects_pediatric_patient(self) -> None:
        res = validate_study_input("head_ich", _valid_head_ncct_meta(PatientAge="012Y"))
        self.assertFalse(res.passed)
        self.assertEqual(res.status, "REJECTED_OOD")
        self.assertTrue(any("Pediatric" in r or "18" in r for r in res.ood_reasons))

    def test_head_ich_rejects_contrast_header_and_hyperdense_sinus(self) -> None:
        res_hdr = validate_study_input("head_ich", _valid_head_ncct_meta(ContrastBolusAgent="Omnipaque 350"))
        self.assertFalse(res_hdr.passed)
        self.assertEqual(res_hdr.status, "REJECTED_OOD")

        # Contrast-filled venous sinus/vessels (> 120 HU exceeding 5% of [-20, 300] tissue voxels)
        contrast_vol = [[[210.0, 225.0], [190.0, 40.0]], [[205.0, 185.0], [45.0, 38.0]]]
        res_hu = validate_study_input("head_ich", _valid_head_ncct_meta(), volume_hu=contrast_vol)
        self.assertFalse(res_hu.passed)
        self.assertEqual(res_hu.status, "REJECTED_OOD")
        self.assertTrue(any("contrast" in r.lower() or "120 HU" in r for r in res_hu.ood_reasons))

    def test_abdomen_accepts_valid_portal_venous_ct(self) -> None:
        res = validate_study_input("abdomen", _valid_abdomen_ct_meta())
        self.assertTrue(res.passed, msg=f"Unexpected abdomen OOD rejection: {res.ood_reasons}")
        self.assertEqual(res.status, "PASSED")


class TestNumericGuardAndSandbox(unittest.TestCase):
    def test_numeric_guard_catches_hallucination_and_replaces_deterministically(self) -> None:
        structured = {
            "triage_priority": "STAT_SUSPECTED_ICH",
            "nnunet_metrics": {
                "detected": True,
                "bleed_or_lesion_volume_cc": 18.2,
                "max_3d_diameter_mm": 38.4,
                "mean_hu": 64.5,
                "anatomical_compartment": "right basal ganglia",
                "midline_shift_mm_est": 3.2,
            },
        }
        # Exact match within tolerance passes
        clean_check = verify_report_numbers(
            "Acute right basal ganglia hematoma measuring 18.2 cc (38.4 mm, 64.5 HU; midline shift 3.2 mm).",
            structured,
            tolerance=0.2,
        )
        self.assertTrue(clean_check["numeric_guard_passed"], msg=str(clean_check))

        # Hallucinated volume 42.5 cc vs JSON 18.2 cc fails and gets replaced deterministically
        hallucinated_report = {
            "findings": "Acute hematoma measuring 42.5 cc in right basal ganglia.",
            "impression": ["Acute 42.5 cc intracranial hemorrhage."],
        }
        updated, guard_meta = enforce_numeric_guard(
            hallucinated_report,
            structured,
            module="head_ich",
            tolerance=0.2,
        )
        self.assertFalse(guard_meta["numeric_guard_passed"])
        self.assertTrue(guard_meta["post_replacement_clean"])
        self.assertEqual(guard_meta["enforcement_action"], "REPLACED_WITH_DETERMINISTIC_PROSE")
        self.assertGreaterEqual(len(guard_meta["numeric_guard_violations"]), 1)
        self.assertNotIn("42.5", updated["findings"])
        self.assertIn("18.2", updated["findings"])

    def test_sandboxed_python_executor_allows_math_and_blocks_exploits(self) -> None:
        ok_res = run_sandboxed_calculation("result = (4.2 * 3.1 * 2.4) / 2.0")
        self.assertEqual(ok_res["status"], "OK", msg=str(ok_res))
        self.assertAlmostEqual(float(ok_res["result"]), 15.624, places=6)

        for evil_snippet in (
            "import os\nresult = os.getcwd()",
            "result = open('/etc/passwd').read()",
            "result = __import__('os').listdir('.')",
            "result = ().__class__.__mro__",
        ):
            blocked = run_sandboxed_calculation(evil_snippet)
            self.assertEqual(blocked["status"], "BLOCKED_AST", msg=f"Failed to block: {evil_snippet} -> {blocked}")


class TestCommercialCleanAndGovernance(unittest.TestCase):
    def test_static_expulsion_audit_across_production_trees(self) -> None:
        always_expelled_pattern = re.compile(
            r"(biomedparse|ct_chat|ct-chat|ct-clip|m3d_lamed|m3dlamed|med3dvlm|ctmr|urdu|[\u0600-\u06ff])",
            flags=re.IGNORECASE,
        )
        # Sprint 6: configurable opt-in 26B MoE orchestrator identifiers strictly scoped to two files only
        moe_26b_pattern = re.compile(r"\b26b\b", flags=re.IGNORECASE)
        moe_26b_allowed_files = {
            "config/profiles.py",
            "pipeline/orchestrator.py",
        }
        # Allowlist strictly for docstrings / negative-control router docs referencing disabled status in profiles.py
        allowed_doc_lines = {
            "config/profiles.py": {
                "- Zero non-commercial / research-only models (`BiomedParse`, `CT-CHAT`, `M3D-LaMed`,",
                "`Med3DVLM`, MRI models, or `26B` 80 GB checkpoints) permitted in production profiles.",
                "while strictly disabling non-commercial / quarantined research VLMs (`ct_chat=False`).",
                'return {"merlin": use_merlin, "ct_chat": False}',
            }
        }
        hits = []
        for sub in ("pipeline", "config", "ui"):
            for cur, dirs, files in os.walk(PROJECT_ROOT / sub):
                dirs[:] = [d for d in dirs if d != "__pycache__"]
                for fn in files:
                    if not fn.endswith(".py"):
                        continue
                    fp = Path(cur) / fn
                    rel = str(fp.relative_to(PROJECT_ROOT)).replace("\\", "/")
                    for idx, line in enumerate(fp.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                        if line.strip() in allowed_doc_lines.get(rel, set()):
                            continue
                        m = always_expelled_pattern.search(line)
                        if m:
                            hits.append(f"{rel}:{idx} [{m.group(0)}]: {line.strip()}")
                        if rel not in moe_26b_allowed_files:
                            m26 = moe_26b_pattern.search(line)
                            if m26:
                                hits.append(f"{rel}:{idx} [{m26.group(0)} outside allowlist]: {line.strip()}")
        self.assertEqual(hits, [], msg=f"Expelled strings found in production code:\n" + "\n".join(hits))

        # Quarantined research modules must carry PRODUCTION_DISABLED = True
        import research_benchmarks.biomedparse_legacy as bp_q
        import research_benchmarks.ct_chat_3d as cc_q
        import research_benchmarks.general_3d_eval as g3_q

        self.assertTrue(bp_q.PRODUCTION_DISABLED)
        self.assertTrue(cc_q.PRODUCTION_DISABLED)
        self.assertTrue(g3_q.PRODUCTION_DISABLED)

    def test_qms_audit_logger_inference_and_monailabel_queue(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            fake_weight = td_p / "dummy_weights.bin"
            fake_weight.write_bytes(b"v3.1-clinical-weight-bytes")
            sha = compute_model_checksum(fake_weight)
            self.assertEqual(len(sha), 64)

            logger = QMSAuditLogger(
                audit_dir=td_p / "audit",
                training_queue_dir=td_p / "training_queue" / "nnunet_raw",
            )
            triage_stat = compute_head_ich_triage_priority(
                pillar0_scores={"ich_probability": 78.5},
                nnunet_metrics={"detected": True, "volume_cc": 4.2},
                ood_passed=True,
            )
            self.assertEqual(triage_stat, "STAT_SUSPECTED_ICH")
            self.assertEqual(
                compute_head_ich_triage_priority({"ich_probability": 5.0}, {"detected": False, "volume_cc": 0.0}, True),
                "ROUTINE_NO_ICH_DETECTED",
            )
            self.assertEqual(
                compute_head_ich_triage_priority({"ich_probability": 99.0}, None, ood_passed=False),
                "REJECTED_OOD",
            )

            rec = logger.log_inference_run(
                run_id="run_test_001",
                module="head_ich",
                profile="colab_t4",
                study_uid="1.2.840.10008.1",
                series_uid="1.2.840.10008.2",
                models_executed=[{"name": "Pillar0-HeadCT", "version": "1.0", "weight_sha256": sha}],
                ood_gate_result={"passed": True, "status": "PASSED", "ood_reasons": []},
                triage_priority=triage_stat,
                numeric_guard_passed=True,
            )
            self.assertEqual(rec["pipeline_version"], "3.1")
            self.assertEqual(rec["triage_priority"], "STAT_SUSPECTED_ICH")

            lines = logger.jsonl_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(lines), 1)
            self.assertEqual(json.loads(lines[0])["pipeline_version"], "3.1")

            with contextlib.closing(sqlite3.connect(str(logger.db_path))) as conn:
                row = conn.execute(
                    "SELECT pipeline_version, module, ood_status, triage_priority FROM inference_runs WHERE run_id = ?",
                    ("run_test_001",),
                ).fetchone()
            self.assertEqual(row, ("3.1", "head_ich", "PASSED", "STAT_SUSPECTED_ICH"))

            orig_mask = td_p / "ai_mask.nii.gz"
            edited_mask = td_p / "edited_mask.nii.gz"
            img_file = td_p / "study_0000.nii.gz"
            for f in (orig_mask, edited_mask, img_file):
                f.write_bytes(b"NIFTI_PLACEHOLDER")

            edit_rec = logger.log_monailabel_correction(
                radiologist_id="rad_dr_khan",
                original_ai_mask_path=orig_mask,
                edited_mask_path=edited_mask,
                image_path=img_file,
                dice_delta=0.064,
            )
            queued_dir = Path(edit_rec["queued_dir"])
            self.assertTrue((queued_dir / "imagesTr" / "study_0000.nii.gz").is_file())
            self.assertTrue((queued_dir / "labelsTr" / "edited_mask.nii.gz").is_file())

    def test_totalsegmentator_apache_task_lock_and_head_rgb_and_profiles(self) -> None:
        self.assertEqual(validate_totalsegmentator_task("total"), "total")
        self.assertEqual(validate_totalsegmentator_task("breasts"), "breasts")
        TotalSegmentatorAdapter(task="total")
        TotalSegmentatorAdapter(task="breasts")
        with self.assertRaises(PermissionError):
            validate_totalsegmentator_task("heartchambers_highres")
        with self.assertRaises(PermissionError):
            TotalSegmentatorAdapter(task="tissue_types")

        head_route = route_clinical_module("head_ich", "colab_t4")
        self.assertTrue(head_route["pillar0_head"])
        self.assertFalse(head_route["totalsegmentator"])
        self.assertEqual(head_route["medgemma2_mode"], "brain")

        abd_route = route_clinical_module("abdomen", "hospital_24gb")
        self.assertFalse(abd_route["pillar0_head"])
        self.assertTrue(abd_route["totalsegmentator"] and abd_route["merlin"])
        self.assertEqual(abd_route["totalseg_task"], "total")

        with self.assertRaises(ValueError):
            get_compute_profile("eval_3d")
        with self.assertRaises(ValueError):
            get_compute_profile("production_pacs")
        self.assertEqual(route_3d_vlm_models("chest", lung_volume_cc=1500.0), {"merlin": False, "ct_chat": False})

        # Head CT 3-window RGB check: Brain [0, 80], Subdural [-20, 180], Bone [-200, 1000]
        rgb = encode_head_ct_slice_medgemma2_rgb([[40.0, 80.0], [1000.0, -200.0]])
        self.assertEqual(int(rgb[0][0][0]), 128)  # 40 HU -> mid Brain window [0, 80]
        self.assertEqual(int(rgb[0][1][0]), 255)  # 80 HU -> top Brain window
        self.assertEqual(int(rgb[1][0][2]), 255)  # 1000 HU -> top Bone window
        self.assertEqual(int(rgb[1][1][2]), 0)    # -200 HU -> bottom Bone window

    def test_v311_stage1_nearest_neighbor_shape_alignment_totalseg_env_and_affine(self) -> None:
        # 1. Regression for PA1/ST0 crash: HU (64, 64, 40) vs native organ_label_map (128, 128, 80)
        vol_hu = [[[48.0 for _ in range(40)] for _ in range(64)] for _ in range(64)]
        lbl_map = [[[0 for _ in range(80)] for _ in range(128)] for _ in range(128)]
        # Populate 4 distinct organ blocks on the (128, 128, 80) grid: liver=1, spleen=2, kidney_r=3, aorta=8
        for x in range(16, 40):
            for y in range(16, 40):
                for z in range(10, 30):
                    lbl_map[x][y][z] = 1
        for x in range(80, 104):
            for y in range(16, 40):
                for z in range(10, 30):
                    lbl_map[x][y][z] = 2
        for x in range(20, 44):
            for y in range(70, 94):
                for z in range(20, 50):
                    lbl_map[x][y][z] = 3
        for x in range(56, 68):
            for y in range(56, 68):
                for z in range(15, 65):
                    lbl_map[x][y][z] = 8

        with tempfile.TemporaryDirectory() as td:
            stage1_json = Path(td) / "stage1_anatomy.json"
            out = run_stage1_anatomy(
                volume_hu=vol_hu,
                spacing_mm=(2.0, 2.0, 2.0),
                monai_label_map=lbl_map,
                study_metadata={"region": "abdomen"},
                output_json_path=stage1_json,
            )
            atlas = out["_fused_atlas"]
            if hasattr(atlas, "shape"):
                self.assertEqual(tuple(int(s) for s in atlas.shape), (64, 64, 40))
                present_ids = {int(v) for v in set(atlas.flatten().tolist())}
            else:
                self.assertEqual((len(atlas), len(atlas[0]), len(atlas[0][0])), (64, 64, 40))
                present_ids = {
                    int(val)
                    for plane in atlas
                    for row in plane
                    for val in row
                }
            # Exact integer organ IDs preserved without interpolation artifacts
            self.assertTrue(present_ids.issubset({0, 1, 2, 3, 8}), msg=f"Unexpected IDs: {present_ids}")
            self.assertTrue({1, 2, 3, 8}.issubset(present_ids), msg=f"Missing organs: {present_ids}")
            persisted = json.loads(stage1_json.read_text(encoding="utf-8"))
            self.assertTrue(persisted["grid_alignment"]["aligned"])
            self.assertEqual(persisted["grid_alignment"]["original_shape"], [128, 128, 80])
            self.assertEqual(persisted["grid_alignment"]["aligned_shape"], [64, 64, 40])

        # 2. Verify TotalSegmentator weight path & TOTALSEG_HOME_DIR env wiring
        orig_ts_env = os.environ.pop("TOTALSEG_HOME_DIR", None)
        try:
            cfg = load_config(apply_env=True)
            self.assertEqual(cfg.weights.totalsegmentator_weights_dir.name, "totalsegmentator")
            self.assertEqual(os.environ.get("TOTALSEG_HOME_DIR"), str(cfg.weights.totalsegmentator_weights_dir))
        finally:
            if orig_ts_env is not None:
                os.environ["TOTALSEG_HOME_DIR"] = orig_ts_env
            else:
                os.environ.pop("TOTALSEG_HOME_DIR", None)

        # 3. Verify build_resampled_affine scales column norms to (2.0, 2.0, 2.0) preserving origin & sign
        import math
        orig_aff = [
            [-0.75, 0.0, 0.0, 120.5],
            [0.0, -0.75, 0.0, 95.25],
            [0.0, 0.0, 2.5, -40.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
        new_aff = build_resampled_affine(orig_aff, (0.75, 0.75, 2.5), (2.0, 2.0, 2.0))
        norms = [math.sqrt(sum(float(new_aff[r][c]) ** 2 for r in range(3))) for c in range(3)]
        for c in range(3):
            self.assertAlmostEqual(norms[c], 2.0, places=5)
        self.assertLess(float(new_aff[0][0]), 0.0)
        self.assertLess(float(new_aff[1][1]), 0.0)
        self.assertGreater(float(new_aff[2][2]), 0.0)
        self.assertAlmostEqual(float(new_aff[0][3]), 120.5, places=5)
        self.assertAlmostEqual(float(new_aff[1][3]), 95.25, places=5)
        self.assertAlmostEqual(float(new_aff[2][3]), -40.0, places=5)

    def test_v312_zero_compromise_ram_optimizations(self) -> None:
        # 1. TotalSegmentatorAdapter strictly locked to fast=False (1.5mm) + single-threaded workers
        ts_default = TotalSegmentatorAdapter(task="total")
        self.assertFalse(ts_default.fast)
        self.assertEqual(ts_default.nr_thr_resamp, 1)
        self.assertEqual(ts_default.nr_thr_saving, 1)
        with self.assertRaises(ValueError):
            TotalSegmentatorAdapter(task="total", fast=True)

        # 2. release_memory() executes cleanly and emits CPU RSS + GPU VRAM dict
        mem_info = release_memory("unit_test_v312")
        self.assertEqual(mem_info["stage"], "unit_test_v312")
        self.assertIsInstance(mem_info["cpu_rss_gb"], float)
        self.assertIsInstance(mem_info["gpu_vram_gb"], float)

        # 3. Direct-to-GPU 4-bit MedGemma 2 E4B load kwargs check
        lk = MedGemma2VLM.build_load_kwargs(
            profile="colab_t4",
            is_local=True,
            cuda_available=True,
            load_in_4bit=True,
            supports_use_kernels=True,
            bnb_config="DUMMY_BNB_NF4",
        )
        self.assertTrue(lk["low_cpu_mem_usage"])
        self.assertEqual(lk["device_map"], {"": 0})
        self.assertEqual(lk["quantization_config"], "DUMMY_BNB_NF4")
        self.assertFalse(lk["use_kernels"])

        # 4. Sequential one-at-a-time secondary series loading & cleanup spy
        import weakref

        live_raw_holders = []
        active_weakrefs = []

        class _DummySec:
            def __init__(self, hu_val: float) -> None:
                self.volume_hu = [[[hu_val, hu_val + 1.0], [hu_val, hu_val]]]
                self.volume_normalized = [[[0.5, 0.5], [0.5, 0.5]]]
                self.spacing_mm = (2.0, 2.0, 2.0)

        def _spy_loader(path: Path) -> Any:
            # Verify all previously loaded raw secondary objects were garbage collected
            alive = [r for r in active_weakrefs if r() is not None]
            self.assertEqual(len(alive), 0, msg="Previous secondary raw object was still alive in RAM!")
            idx_val = 50.0 if "SE2" in str(path) else 190.0
            obj = _DummySec(idx_val)
            active_weakrefs.append(weakref.ref(obj))
            live_raw_holders.append(str(path))
            return obj

        def _spy_coreg(ref_hu: Any, ref_sp: Any, sec_hu: Any, sec_sp: Any) -> Dict[str, Any]:
            return {"registered_volume_hu_xyz": sec_hu, "method": "spy"}

        kept = [
            {"series_path": str(PROJECT_ROOT / "SE18"), "contrast_phase": "portal_venous"},
            {"series_path": str(PROJECT_ROOT / "SE2"), "contrast_phase": "non_contrast"},
            {"series_path": str(PROJECT_ROOT / "SE8"), "contrast_phase": "arterial"},
        ]
        phases = load_and_coregister_secondary_series(
            kept_series=kept,
            primary_series_path=PROJECT_ROOT / "SE18",
            reference_volume_hu_xyz=[[[110.0, 111.0], [110.0, 110.0]]],
            reference_spacing_mm=(2.0, 2.0, 2.0),
            loader_fn=_spy_loader,
            coregister_fn=_spy_coreg,
        )
        self.assertEqual(set(phases.keys()), {"portal_venous", "non_contrast", "arterial"})
        self.assertEqual(len(live_raw_holders), 2)
        self.assertTrue(all(r() is None for r in active_weakrefs))

    def test_v313_organ_measurements_coercion_and_t4_vram_headroom(self) -> None:
        # 1. Exact reproduction of A100 ValidationError: list of "organ: metric" strings -> dict
        rep = validate_structured_report_dict(
            {
                "technique": "3D CT (abdomen, phase=portal_venous).",
                "clinical_indication": "Abdominal CT evaluation.",
                "organ_measurements": ["liver: 1447.2 cc, max diameter 205.2 mm."],
                "study_metadata": None,
                "findings_by_system": None,
                "pathology_findings": None,
                "differential_diagnoses": None,
                "findings": "Segmented liver measuring 1447.2 cc (205.2 mm).",
                "impression": ["Quantified liver morphology; awaiting radiologist sign-off."],
                "discordance_alerts": None,
                "uncertainty_and_limitations": "Single-phase CT limitations apply; clinical correlation required.",
            }
        )
        self.assertEqual(
            rep.organ_measurements,
            {"liver": "1447.2 cc, max diameter 205.2 mm."},
        )
        self.assertEqual(rep.study_metadata, {})
        self.assertEqual(rep.pathology_findings, [])
        self.assertEqual(rep.differential_diagnoses, [])
        self.assertEqual(rep.discordance_alerts, [])

        # Extra normalizer coverage: colon-free string, list of dicts merge, None/empty
        self.assertEqual(
            normalize_organ_measurements(["unstructured measurement"]),
            {"item_0": "unstructured measurement"},
        )
        self.assertEqual(
            normalize_organ_measurements([{"liver": "1400 cc"}, {"spleen": "210 cc"}]),
            {"liver": "1400 cc", "spleen": "210 cc"},
        )
        self.assertEqual(normalize_organ_measurements(None), {})

        # 2. Lossless T4 VRAM headroom kwargs (fp16 dtype + max_memory offload < 18 GB)
        lk_t4 = MedGemma2VLM.build_load_kwargs(
            profile="colab_t4",
            is_local=True,
            cuda_available=True,
            load_in_4bit=True,
            bnb_config="BNB",
            torch_dtype="fp16",
            total_vram_gb=14.74,
            supports_dtype_kwarg=True,
        )
        self.assertEqual(lk_t4["dtype"], "fp16")
        self.assertNotIn("torch_dtype", lk_t4)
        self.assertEqual(lk_t4["device_map"], "auto")
        self.assertEqual(lk_t4["max_memory"], {0: "12GiB", "cpu": "32GiB"})
        self.assertTrue(lk_t4["low_cpu_mem_usage"])

        lk_compat = MedGemma2VLM.build_load_kwargs(
            profile="colab_t4",
            is_local=True,
            cuda_available=True,
            load_in_4bit=True,
            bnb_config="BNB",
            torch_dtype="fp16",
            total_vram_gb=14.74,
            supports_dtype_kwarg=False,
        )
        self.assertEqual(lk_compat["torch_dtype"], "fp16")
        self.assertNotIn("dtype", lk_compat)

        # High-VRAM GPU (>= 18 GB) stays pinned directly on GPU 0 without CPU offload
        lk_a100 = MedGemma2VLM.build_load_kwargs(
            profile="hospital_24gb",
            is_local=True,
            cuda_available=True,
            load_in_4bit=False,
            torch_dtype="bf16",
            total_vram_gb=40.0,
            supports_dtype_kwarg=True,
        )
        self.assertEqual(lk_a100["device_map"], {"": 0})
        self.assertNotIn("max_memory", lk_a100)

        # 3. Verify Colab notebooks use exported scan_study_directory (no inspect_study_series) & valid AST
        import ast

        for nb_name in ("01_colab_env.ipynb", "01_colab_env_and_smoke_test.ipynb"):
            nb_path = PROJECT_ROOT / "notebooks" / nb_name
            raw_txt = nb_path.read_text(encoding="utf-8")
            self.assertNotIn("inspect_study_series", raw_txt)
            self.assertIn("scan_study_directory", raw_txt)
            nb_obj = json.loads(raw_txt)
            for idx, cell in enumerate(nb_obj.get("cells", [])):
                if cell.get("cell_type") == "code":
                    src = "".join(ln for ln in cell.get("source", []) if not ln.lstrip().startswith("!"))
                    ast.parse(src, filename=f"{nb_name}#cell{idx}")

    def test_v314_clinical_accuracy_and_clean_html_rendering(self) -> None:
        # (a) Non-contrast gating: enhancing foci (40 HU NC -> 350 HU PV) MUST NOT be flagged as calculi
        nx, ny, nz = 12, 12, 12
        org_map = [[[0 for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]
        vol_nc = [[[35.0 for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]
        vol_pv = [[[70.0 for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]
        # Kidney right (id=3) and Pancreas (id=5) + Aorta (id=8)
        for x in range(1, 5):
            for y in range(2, 6):
                for z in range(2, 10):
                    org_map[x][y][z] = 3
                    vol_nc[x][y][z] = 40.0
                    vol_pv[x][y][z] = 90.0
        for x in range(6, 11):
            for y in range(2, 6):
                for z in range(2, 10):
                    org_map[x][y][z] = 5
                    vol_nc[x][y][z] = 40.0
                    vol_pv[x][y][z] = 85.0
        for x in range(5, 6):
            for y in range(7, 9):
                for z in range(2, 10):
                    org_map[x][y][z] = 8
                    vol_nc[x][y][z] = 42.0
                    vol_pv[x][y][z] = 140.0
        # Focal enhancing renal collecting-system contrast & pancreatic vessel: 40 HU NC -> 350 HU PV
        for x, y, z in ((2, 3, 4), (2, 3, 5), (3, 3, 4), (8, 3, 5), (8, 4, 5), (8, 3, 6)):
            vol_nc[x][y][z] = 40.0
            vol_pv[x][y][z] = 350.0

        panel_enh = extract_multi_organ_biomarker_panel(
            volume_hu=vol_pv,
            organ_label_map=org_map,
            spacing_mm=(2.0, 2.0, 2.0),
            phase_hu_volumes={"non_contrast": vol_nc, "portal_venous": vol_pv},
        )
        enh_flag_types = [f.get("flag_type") for f in panel_enh.get("diffuse_disease_flags", [])]
        self.assertNotIn("CALCIFICATION_OR_CALCULUS_SCREEN", enh_flag_types)
        self.assertNotIn("HIGH_ATTENUATION_FOCI_SCREEN", enh_flag_types)
        self.assertEqual(panel_enh.get("calcification_findings"), [])

        # Stage 4 must also suppress contrast-enhancing calcification candidate (ΔHU > +25 HU)
        stone_mask = [[[0 for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]
        for x, y, z in ((2, 3, 4), (2, 3, 5), (3, 3, 4)):
            stone_mask[x][y][z] = 1
        s4_suppressed = run_stage4_classification(
            stage3_payload={
                "verified_lesions": [
                    {
                        "prompt": "nephrolithiasis / renal calculus",
                        "mean_hu": 350.0,
                        "lesion_count": 1,
                        "largest_lesion": {"max_3d_diameter_mm": 6.0, "mean_hu": 350.0, "anatomical_subregion": "right kidney (interpolar / mid pole)"},
                    }
                ]
            },
            phase_hu_volumes={"non_contrast": vol_nc, "portal_venous": vol_pv},
            lesion_masks={"nephrolithiasis / renal calculus": stone_mask},
            organ_panel=panel_enh,
        )
        self.assertEqual(s4_suppressed["classified_count"], 0)
        self.assertEqual(len(s4_suppressed["suppressed_contrast_artifacts"]), 1)

        # True non-enhancing stone (220 HU NC -> 225 HU PV) MUST still be detected
        for x, y, z in ((2, 4, 6), (2, 4, 7), (3, 4, 6)):
            vol_nc[x][y][z] = 220.0
            vol_pv[x][y][z] = 225.0
        panel_stone = extract_multi_organ_biomarker_panel(
            volume_hu=vol_pv,
            organ_label_map=org_map,
            spacing_mm=(2.0, 2.0, 2.0),
            phase_hu_volumes={"non_contrast": vol_nc, "portal_venous": vol_pv},
        )
        stone_types = [f.get("flag_type") for f in panel_stone.get("diffuse_disease_flags", [])]
        self.assertIn("CALCIFICATION_OR_CALCULUS_SCREEN", stone_types)
        self.assertIn("HIGH_ATTENUATION_FOCI_SCREEN", stone_types)

        # (b) Attenuation labeling & "interpolar" typo fix
        self.assertEqual(
            classify_parenchyma_relative_attenuation(-447.0, 40.0, -200.0, -850.0)["attenuation_characterization"],
            "ground-glass / subsolid",
        )
        self.assertEqual(
            classify_parenchyma_relative_attenuation(8.0, 4.0, 18.0, 50.0)["attenuation_characterization"],
            "hypodense / fluid",
        )
        self.assertEqual(
            classify_parenchyma_relative_attenuation(55.0, 6.0, 75.0, 58.0)["attenuation_characterization"],
            "soft-tissue",
        )
        self.assertEqual(
            classify_parenchyma_relative_attenuation(220.0, 12.0, 260.0, 45.0)["attenuation_characterization"],
            "hyperdense / calcified",
        )
        sub_txt = compute_subregion_from_bbox("kidney_left", (5.0, 5.0, 5.0), (0, 10, 0, 10, 0, 10))
        self.assertIn("interpolar", sub_txt)
        self.assertNotIn("interpollar", sub_txt)

        # (c) HTML export: RSNA population, Numeric Guard badge, zero MedGemma 1.5 / None% / interpollar / raw **
        sample_panel = {
            "detected_contrast_phase": "portal_venous / venous",
            "organs": {
                "liver": {"volume_cc": 1447.2, "max_3d_diameter_mm": 205.2, "mean_hu": 68.5},
                "spleen": {"volume_cc": 210.4, "max_3d_diameter_mm": 112.0, "mean_hu": 84.1},
                "kidney_left": {"volume_cc": 132.0, "max_3d_diameter_mm": 104.0, "mean_hu": 95.0},
            },
            "diffuse_disease_flags": [],
            "calcification_findings": [],
            "cyst_findings": [],
            "chest_screen_flags": [],
            "bone_screen_flags": [],
            "extravesical_peritoneal_fluid": {"detected": False, "volume_cc": 0.0},
            "urinary_bladder_context": {"volume_cc": 180.0, "bladder_z_min": 0, "bladder_z_max": 20},
        }
        rsna_sys = build_rsna_findings_by_system(organ_panel=sample_panel)
        self.assertIn("1447.2 cc", rsna_sys["liver_and_biliary"])
        self.assertNotIn("Not specifically evaluated", rsna_sys["liver_and_biliary"])
        imp_list = build_verified_impression("ROUTINE_ABDOMEN_REVIEW", organ_panel=sample_panel)
        self.assertGreaterEqual(len(imp_list), 2)

        rep = validate_structured_report_dict(
            {
                "technique": "3D CT Abdomen",
                "clinical_indication": "Routine abdominal CT follow-up.",
                "findings": "**Liver:** Homogeneous parenchyma.\n\n**Kidneys:** No stone seen.",
                "findings_by_system": rsna_sys,
                "impression": imp_list,
                "discordance_alerts": ["Duplicate Alert", "Duplicate Alert"],
                "uncertainty_and_limitations": "Single-center technical limits apply.",
            }
        ).to_dict()
        html_out = build_draft_report_html(
            report=rep,
            measurements_payload={
                "study_metadata": {"modality": "CT", "detected_contrast_phase": "portal_venous"},
                "measurement": {"model_name": "TotalSegmentator", "prompt": "liver", "detected": True, "mean_probability_pct": None, "volume_cc": 1447.2, "max_diameter_mm": 205.2},
            },
            consensus={
                "inter_model_agreement": {"overall_agreement_state": "FULL_CONSENSUS", "spatial_dice_pct": 95.0},
                "discordant_or_contradicted_findings": [],
            },
            audit_log={
                "numeric_guard": {"numeric_guard_passed": True},
                "numeric_guard_status": "PASSED",
                "timestamp_utc": "2026-12-11T09:00:00Z",
                "medgemma_blinded_visual_pass": {"prompt": "liver", "target_visually_present": True, "token_probability_pct": None},
            },
            organ_panel=sample_panel,
        )
        self.assertNotIn("MedGemma 1.5 4B", html_out)
        self.assertNotIn("None%", html_out)
        self.assertNotIn("N/A%", html_out)
        self.assertNotIn("interpollar", html_out)
        self.assertNotIn("**", html_out)
        self.assertIn("MedGemma 2 E4B", html_out)
        self.assertIn("N/A (Deterministic)", html_out)
        self.assertIn("<strong>Liver:</strong>", html_out)
        self.assertIn("NUMERIC GUARD: PASSED", html_out)
        self.assertEqual(html_out.count("Duplicate Alert"), 1)

    def test_v315_focal_hypodense_hepatic_mass_detection(self) -> None:
        # Synthetic 3D portal-venous liver (86 HU parenchyma) with:
        #   1) ~40 mm right-lobe solid/hypovascular mass (42 HU)
        #   2) ~12 mm left-lobe simple hepatic cyst (8 HU)
        #   3) 1x1x15 tubular vessel decoy (45 HU) -> must be suppressed by compactness filter
        nx, ny, nz = 28, 28, 24
        spacing = (4.0, 4.0, 4.0)
        vol_hu = [[[-800.0 for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]
        org_map = [[[0 for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]

        # Liver (id=1): x=2..25, y=2..25, z=2..21 (86 HU healthy parenchyma)
        for x in range(2, 26):
            for y in range(2, 26):
                for z in range(2, 22):
                    org_map[x][y][z] = 1
                    vol_hu[x][y][z] = 86.0

        # Aorta (id=8): portal-venous enhancement 130 HU
        for x in range(26, 28):
            for y in range(12, 15):
                for z in range(4, 19):
                    org_map[x][y][z] = 8
                    vol_hu[x][y][z] = 130.0

        # Right hepatic lobe focal solid mass (rx >= 0.42 in RAS: center x=18, y=12, z=11; radius ~4.8 vox -> ~40 mm)
        for x in range(12, 25):
            for y in range(6, 19):
                for z in range(5, 18):
                    if ((x - 18.0) / 4.8) ** 2 + ((y - 12.0) / 4.8) ** 2 + ((z - 11.0) / 4.8) ** 2 <= 1.0:
                        vol_hu[x][y][z] = 42.0

        # Left hepatic lobe simple cyst (12 mm, 8 HU) — must stay distinct from focal hepatic mass
        for x in range(5, 8):
            for y in range(11, 14):
                for z in range(10, 13):
                    vol_hu[x][y][z] = 8.0

        # Thin tubular hepatic vessel decoy (1x1x15 = 4x4x60 mm, elongation=15 > 3.5) at 45 HU
        for z in range(4, 19):
            vol_hu[11][20][z] = 45.0

        panel = extract_multi_organ_biomarker_panel(
            volume_hu=vol_hu,
            organ_label_map=org_map,
            spacing_mm=spacing,
            region="abdomen",
        )
        self.assertEqual(panel["detected_contrast_phase"], "portal_venous / venous")
        hep_masses = panel.get("hepatic_mass_findings") or []
        self.assertEqual(len(hep_masses), 1, msg=f"Expected 1 focal hepatic mass (no cyst/vessel decoy), got {hep_masses}")
        hm = hep_masses[0]
        self.assertGreaterEqual(hm["max_3d_diameter_mm"], 34.0)
        self.assertLessEqual(hm["max_3d_diameter_mm"], 46.0)
        self.assertGreater(hm["volume_cc"], 15.0)
        self.assertAlmostEqual(hm["mean_hu"], 42.0, delta=0.5)
        self.assertLessEqual(hm["hu_delta"], -40.0)
        self.assertIn("right hepatic lobe", hm["subregion"].lower())

        # Simple 8 HU cyst captured separately in cyst_findings
        cysts = panel.get("cyst_findings") or []
        self.assertTrue(any("liver" in c["organ"] and c["mean_hu"] <= 12.0 for c in cysts))

        # End-to-end Stage 2 -> Stage 3 -> Stage 4 -> Triage -> RSNA/Impression/Differentials -> HTML
        s2 = run_stage2_detection(
            volume_hu=vol_hu,
            organ_label_map=org_map,
            spacing_mm=spacing,
            organ_panel=panel,
            region="abdomen",
        )
        self.assertTrue(any(c.get("prompt_or_type") == "focal hepatic mass" for c in s2["candidates"]))

        s3 = run_stage3_segmentation(
            volume_hu=vol_hu,
            organ_label_map=org_map,
            spacing_mm=spacing,
            stage2_candidates=s2["candidates"],
        )
        hm_s3 = next((x for x in s3["verified_lesions"] if x.get("prompt") == "focal hepatic mass"), None)
        self.assertIsNotNone(hm_s3, msg=f"Focal hepatic mass missing in Stage 3: {s3}")
        self.assertGreaterEqual(hm_s3["max_3d_diameter_mm"], 34.0)
        self.assertAlmostEqual(hm_s3["mean_hu"], 42.0, delta=0.5)
        self.assertIn("right hepatic lobe", hm_s3["anatomical_subregion"].lower())

        s4 = run_stage4_classification(
            stage3_payload=s3,
            lesion_masks=s3["_verified_masks"],
            organ_panel=panel,
        )
        hm_s4 = next((x for x in s4["classified_findings"] if x.get("finding_name") == "focal hepatic mass"), None)
        self.assertIsNotNone(hm_s4)
        self.assertEqual(hm_s4["lesion_category"], "focal_hepatic_mass_or_lesion")
        self.assertTrue(any("metastatic" in d.lower() for d in hm_s4["differential_considerations"]))

        triage_prio = compute_abdomen_triage_priority(s4, organ_panel=panel)
        self.assertEqual(triage_prio, "PRIORITY_FOCAL_HEPATIC_MASS_REVIEW")

        rsna = build_rsna_findings_by_system(
            organ_panel=panel,
            pathology_findings=s3["verified_lesions"],
            stage4_classifications=s4,
        )
        self.assertIn("focal hepatic mass", rsna["liver_and_biliary"].lower())
        self.assertNotIn("no focal intra-hepatic calculus/mass flagged", rsna["liver_and_biliary"].lower())

        imp = build_verified_impression(
            triage_priority=triage_prio,
            organ_panel=panel,
            pathology_findings=s3["verified_lesions"],
            stage4_classifications=s4,
        )
        self.assertIn("focal hepatic mass", imp[0].lower())
        self.assertTrue(any("PRIORITY_FOCAL_HEPATIC_MASS_REVIEW" in line for line in imp))

        diffs = synthesize_differential_diagnoses(s3["verified_lesions"], organ_panel=panel)
        self.assertTrue(any("hepatic lesion" in d["primary_finding"].lower() for d in diffs))
        self.assertTrue(any("metastatic" in r.lower() for d in diffs for r in d["ranked_differentials"]))

        rep = validate_structured_report_dict(
            {
                "technique": "3D CT Abdomen (portal venous)",
                "clinical_indication": "Evaluate hepatic parenchyma.",
                "findings": "**Liver:** Hypodense right hepatic lobe focal mass.",
                "findings_by_system": rsna,
                "pathology_findings": s3["verified_lesions"],
                "differential_diagnoses": diffs,
                "impression": imp,
                "uncertainty_and_limitations": "Verify findings against multiphasic imaging and pathology.",
            }
        ).to_dict()
        html_out = build_draft_report_html(
            report=rep,
            measurements_payload={
                "study_metadata": {"modality": "CT", "detected_contrast_phase": "portal_venous / venous"},
                "measurement": {"model_name": "TotalSegmentator", "prompt": "liver", "detected": True, "volume_cc": panel["organs"]["liver"]["volume_cc"], "max_diameter_mm": panel["organs"]["liver"]["max_3d_diameter_mm"]},
                "triage_priority": triage_prio,
            },
            consensus={"inter_model_agreement": {"overall_agreement_state": "HIGH_CONFIDENCE_MULTI_MODEL"}, "discordant_or_contradicted_findings": []},
            audit_log={"numeric_guard_status": "PASSED", "timestamp_utc": "2026-12-11T10:00:00Z"},
            organ_panel=panel,
            pathology_findings=s3["verified_lesions"],
            stage4_classifications=s4,
        )
        self.assertIn("focal hepatic mass", html_out.lower())
        self.assertIn("right hepatic lobe", html_out.lower())
        self.assertIn("Hepatic metastatic disease", html_out)
        self.assertIn("FOCAL_HEPATIC_MASS_SCREEN", html_out)

        # High-contrast Abdomen RGB encoding + liver-prioritized slice selection
        abd_rgb = encode_abdomen_ct_slice_medgemma2_rgb([[50.0, 30.0], [-45.0, 105.0], [-65.0, 185.0]])
        self.assertEqual(int(abd_rgb[0][0][0]), 128)  # 50 HU -> mid Soft Tissue [-150, 250] (W:400/L:50)
        self.assertEqual(int(abd_rgb[0][1][1]), 128)  # 30 HU -> mid Dedicated Liver [-45, 105] (W:150/L:30)
        self.assertEqual(int(abd_rgb[1][0][1]), 0)    # -45 HU -> bottom Dedicated Liver
        self.assertEqual(int(abd_rgb[1][1][1]), 255)  # 105 HU -> top Dedicated Liver
        self.assertEqual(int(abd_rgb[2][0][2]), 0)    # -65 HU -> bottom Portal-Venous [-65, 185] (W:250/L:60)
        self.assertEqual(int(abd_rgb[2][1][2]), 255)  # 185 HU -> top Portal-Venous

        z_sel = select_prioritized_z_indices(nz=140, max_slices=24, priority_z_indices=[11, 52, 98], organ_z_bounds=(20, 110))
        self.assertEqual(len(z_sel), 24)
        self.assertEqual(z_sel, sorted(set(z_sel)))
        for req_z in (11, 52, 98):
            self.assertIn(req_z, z_sel)

    def test_v316_lossless_vision_tower_microbatching(self) -> None:
        import dataclasses

        self.assertEqual(select_vision_chunk_size(15.0), 1)
        self.assertEqual(select_vision_chunk_size(24.0), 2)
        self.assertEqual(select_vision_chunk_size(None), 2)
        self.assertEqual(select_vision_chunk_size(24.0, override=4), 4)

        @dataclasses.dataclass
        class _DummyVisionOut:
            last_hidden_state: Any
            pooler_output: Any
            hidden_states: Any

        class _PyBatchTensor:
            """Pure-Python tensor-like batch container supporting `.shape`, slicing, and `concat_dim0`."""

            def __init__(self, rows: Any) -> None:
                self.rows = list(rows)
                inner_shape: tuple[int, ...] = ()
                cur = self.rows[0] if self.rows else None
                dims = [len(self.rows)]
                while isinstance(cur, (list, tuple)):
                    dims.append(len(cur))
                    cur = cur[0] if cur else None
                self.shape = tuple(dims) if not inner_shape else tuple(dims)

            def __getitem__(self, item: Any) -> Any:
                if isinstance(item, slice):
                    return _PyBatchTensor(self.rows[item])
                return self.rows[item]

            @classmethod
            def concat_dim0(cls, items: Any) -> "_PyBatchTensor":
                merged: list[Any] = []
                for it in items:
                    merged.extend(it.rows)
                return cls(merged)

            def __eq__(self, other: Any) -> bool:
                return isinstance(other, _PyBatchTensor) and self.rows == other.rows

        class _DummyVisionTower:
            def __init__(self) -> None:
                self.seen_pv_batches: list[int] = []
                self.seen_pos_batches: list[int] = []

            def __call__(self, *args: Any, **kwargs: Any) -> Any:
                return self.forward(*args, **kwargs)

            def forward(self, pixel_values: Any, pixel_position_ids: Any = None, attention_mask: Any = None) -> Any:
                b_pv = int(pixel_values.shape[0])
                b_pos = int(pixel_position_ids.shape[0]) if pixel_position_ids is not None else b_pv
                self.seen_pv_batches.append(b_pv)
                self.seen_pos_batches.append(b_pos)
                if hasattr(pixel_values, "rows"):
                    pos_rows = pixel_position_ids.rows if pixel_position_ids is not None else [[0] * len(r) for r in pixel_values.rows]
                    mask_rows = attention_mask.rows if attention_mask is not None else [[1] * len(r) for r in pixel_values.rows]
                    last_h = _PyBatchTensor([
                        [round(pv_v * 0.5 + pos_v * 0.25 + m_v * 0.1, 6) for pv_v, pos_v, m_v in zip(r, pr, mr)]
                        for r, pr, mr in zip(pixel_values.rows, pos_rows, mask_rows)
                    ])
                    pool = _PyBatchTensor([
                        [round(sum(row) / float(len(row)), 6)]
                        for row in last_h.rows
                    ])
                    return _DummyVisionOut(
                        last_hidden_state=last_h,
                        pooler_output=pool,
                        hidden_states=(last_h, pool),
                    )
                # torch.Tensor branch when torch is available
                pos_t = pixel_position_ids if pixel_position_ids is not None else pixel_values * 0.0
                mask_t = attention_mask if attention_mask is not None else (pixel_values * 0.0 + 1.0)
                last_h = pixel_values * 0.5 + pos_t * 0.25 + mask_t * 0.1
                pool = last_h.mean(dim=-1, keepdim=True)
                return _DummyVisionOut(
                    last_hidden_state=last_h,
                    pooler_output=pool,
                    hidden_states=(last_h, pool),
                )

        class _DummyAudioTower:
            def __init__(self) -> None:
                self.moved_to: list[str] = []

            def to(self, device: str) -> "_DummyAudioTower":
                self.moved_to.append(str(device))
                return self

        class _DummyInnerModel:
            def __init__(self) -> None:
                self.vision_tower = _DummyVisionTower()
                self.audio_tower = _DummyAudioTower()

        class _DummyWrapperModel:
            def __init__(self) -> None:
                self.model = _DummyInnerModel()

        # 1. Pure-Python B=24 reference vs chunk=2 and chunk=1
        pv_py = _PyBatchTensor([[float(b * 10 + j) for j in range(6)] for b in range(24)])
        pos_py = _PyBatchTensor([[float(b + j * 0.5) for j in range(6)] for b in range(24)])
        mask_py = _PyBatchTensor([[1.0 if (b + j) % 2 == 0 else 0.0 for j in range(6)] for b in range(24)])

        m_ref = _DummyWrapperModel()
        ref_out = m_ref.model.vision_tower(pv_py, pixel_position_ids=pos_py, attention_mask=mask_py)
        self.assertEqual(m_ref.model.vision_tower.seen_pv_batches, [24])

        m_chunk2 = _DummyWrapperModel()
        meta2 = install_vision_tower_microbatching(m_chunk2, vision_chunk_size=2)
        self.assertTrue(meta2["installed"])
        self.assertEqual(meta2["vision_chunk_size"], 2)
        chunk2_out = m_chunk2.model.vision_tower(pv_py, pixel_position_ids=pos_py, attention_mask=mask_py)
        self.assertEqual(max(m_chunk2.model.vision_tower.seen_pv_batches), 2)
        self.assertEqual(len(m_chunk2.model.vision_tower.seen_pv_batches), 12)
        self.assertEqual(m_chunk2.model.vision_tower.seen_pos_batches, m_chunk2.model.vision_tower.seen_pv_batches)
        self.assertEqual(chunk2_out.last_hidden_state, ref_out.last_hidden_state)
        self.assertEqual(chunk2_out.pooler_output, ref_out.pooler_output)
        self.assertEqual(chunk2_out.hidden_states, ref_out.hidden_states)

        # Idempotent wrapping guard + chunk=1 check
        meta2_dup = install_vision_tower_microbatching(m_chunk2, vision_chunk_size=2)
        self.assertTrue(meta2_dup.get("already_wrapped"))

        m_chunk1 = _DummyWrapperModel()
        install_vision_tower_microbatching(m_chunk1, vision_chunk_size=1)
        chunk1_out = m_chunk1.model.vision_tower(pv_py, pixel_position_ids=pos_py, attention_mask=mask_py)
        self.assertEqual(m_chunk1.model.vision_tower.seen_pv_batches, [1] * 24)
        self.assertEqual(chunk1_out.last_hidden_state, ref_out.last_hidden_state)

        # Audio tower offload + loaded memory telemetry
        aud_res = offload_unused_audio_tower(m_chunk2)
        self.assertTrue(aud_res["offloaded"])
        self.assertEqual(m_chunk2.model.audio_tower.moved_to, ["cpu"])
        mem_log = _log_medgemma2_loaded_memory("4bit-NF4/float16", 2)
        self.assertEqual(mem_log["vision_chunk_size"], 2)

        # 2. Real torch.Tensor parity check when torch is installed (e.g., Colab GPU/CPU)
        try:
            import torch

            pv_t = torch.arange(24 * 6, dtype=torch.float32).reshape(24, 6)
            pos_t = torch.arange(24 * 6, dtype=torch.float32).reshape(24, 6) * 0.25
            t_ref_model = _DummyWrapperModel()
            t_ref_out = t_ref_model.model.vision_tower(pv_t, pixel_position_ids=pos_t)
            t_chunk_model = _DummyWrapperModel()
            install_vision_tower_microbatching(t_chunk_model, vision_chunk_size=2)
            t_chunk_out = t_chunk_model.model.vision_tower(pv_t, pixel_position_ids=pos_t)
            self.assertEqual(max(t_chunk_model.model.vision_tower.seen_pv_batches), 2)
            self.assertEqual(len(t_chunk_model.model.vision_tower.seen_pv_batches), 12)
            self.assertTrue(torch.allclose(t_chunk_out.last_hidden_state, t_ref_out.last_hidden_state, atol=0.0, rtol=0.0))
            self.assertTrue(torch.allclose(t_chunk_out.pooler_output, t_ref_out.pooler_output, atol=0.0, rtol=0.0))
        except ImportError:
            pass

    def test_v317_visual_imaging_reference_gallery_and_triphasic_strip(self) -> None:
        from PIL import Image

        self.assertEqual(select_ct_window_for_finding("focal hepatic mass", "right hepatic lobe"), (150.0, 30.0, "Liver W:150 / L:30"))
        self.assertEqual(select_ct_window_for_finding("lung nodule", "right lung"), (1500.0, -600.0, "Lung W:1500 / L:-600"))
        self.assertEqual(select_ct_window_for_finding("pancreatic cyst", "pancreatic body"), (400.0, 50.0, "Soft Tissue W:400 / L:50"))

        nx, ny, nz = 24, 24, 20
        vol_nc = [[[40.0 + ((x + y) % 15) for _ in range(nz)] for y in range(ny)] for x in range(nx)]
        vol_art = [[[55.0 + ((x + y) % 15) for _ in range(nz)] for y in range(ny)] for x in range(nx)]
        vol_pv = [[[85.0 + ((x + y) % 15) for _ in range(nz)] for y in range(ny)] for x in range(nx)]

        # Distinct focal hepatic mass (peak_z=8), lung nodule (peak_z=15), pancreatic cyst (peak_z=6)
        liver_mask = [[[0 for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]
        for x in range(13, 18):
            for y in range(9, 14):
                for z in range(7, 10):
                    liver_mask[x][y][z] = 1
                    vol_nc[x][y][z] = 38.0
                    vol_art[x][y][z] = 44.0
                    vol_pv[x][y][z] = 42.0

        lung_mask = [[[0 for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]
        for x in range(5, 8):
            for y in range(10, 13):
                for z in range(14, 17):
                    lung_mask[x][y][z] = 1
                    vol_pv[x][y][z] = -250.0

        panc_mask = [[[0 for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]
        for x in range(10, 13):
            for y in range(14, 17):
                for z in range(5, 8):
                    panc_mask[x][y][z] = 1
                    vol_pv[x][y][z] = 12.0

        s4_payload = {
            "classified_findings": [
                {
                    "finding_name": "focal hepatic mass",
                    "lesion_category": "focal_hepatic_mass_or_lesion",
                    "subregion_location": "right hepatic lobe",
                    "largest_diameter_mm": 38.5,
                    "total_volume_cc": 22.4,
                    "mean_hu": 42.0,
                    "slice_index": 8,
                },
                {
                    "finding_name": "lung nodule",
                    "lesion_category": "pulmonary_nodule_or_consolidation",
                    "subregion_location": "right lung (lower zone / base)",
                    "largest_diameter_mm": 14.0,
                    "total_volume_cc": 1.45,
                    "mean_hu": -250.0,
                    "slice_index": 15,
                },
                {
                    "finding_name": "pancreatic cyst",
                    "lesion_category": "simple_cyst",
                    "subregion_location": "pancreatic body",
                    "largest_diameter_mm": 11.2,
                    "total_volume_cc": 0.95,
                    "mean_hu": 12.0,
                    "slice_index": 6,
                },
            ]
        }
        panel = {
            "detected_contrast_phase": "portal_venous / venous",
            "organs": {
                "liver": {"volume_cc": 1450.0, "max_3d_diameter_mm": 210.0, "mean_hu": 88.0},
            },
            "cyst_findings": [
                {
                    "organ": "kidney_left",
                    "finding_name": "left kidney (lower pole) simple cortical cyst",
                    "subregion": "left kidney (lower pole)",
                    "max_3d_diameter_mm": 10.5,
                    "volume_cc": 0.62,
                    "mean_hu": 8.5,
                    "slice_index": 11,
                    "centroid_voxel": [18.0, 12.0, 11.0],
                },
                {
                    "organ": "kidney_right",
                    "finding_name": "tiny renal subthreshold cyst",
                    "subregion": "right kidney (upper pole)",
                    "max_3d_diameter_mm": 5.5,
                    "volume_cc": 0.08,
                    "mean_hu": 10.0,
                    "slice_index": 12,
                },
            ],
        }
        phase_vols = {"non_contrast": vol_nc, "arterial": vol_art, "portal_venous": vol_pv}
        masks_map = {
            "focal hepatic mass": liver_mask,
            "lung nodule": lung_mask,
            "pancreatic cyst": panc_mask,
        }

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            key_png = td_p / "key_slices.png"
            Image.new("RGB", (300, 100), (40, 50, 60)).save(key_png)

            gallery, tri_info = generate_finding_visual_gallery(
                volume_hu=vol_pv,
                output_dir=td_p,
                stage4_classifications=s4_payload,
                verified_masks=masks_map,
                organ_panel=panel,
                phase_hu_volumes=phase_vols,
            )
            self.assertEqual(len(gallery), 4, msg=f"Expected 3 Stage 4 + 1 >=8mm cyst (not 5.5mm), got {gallery}")
            windows_used = {g["finding_name"]: g["window_label"] for g in gallery}
            self.assertEqual(windows_used["focal hepatic mass"], "Liver W:150 / L:30")
            self.assertEqual(windows_used["lung nodule"], "Lung W:1500 / L:-600")
            self.assertEqual(windows_used["pancreatic cyst"], "Soft Tissue W:400 / L:50")
            self.assertIn("left kidney", " ".join(windows_used.keys()))
            for g in gallery:
                gp = Path(g["png_path"])
                self.assertTrue(gp.is_file())
                self.assertEqual(gp.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")

            self.assertIsNotNone(tri_info)
            tri_png = Path(tri_info["png_path"])
            self.assertTrue(tri_png.is_file())
            self.assertEqual(tri_png.read_bytes()[:8], b"\x89PNG\r\n\x1a\n")
            self.assertEqual(tri_info["phases"], ["Non-Contrast", "Arterial", "Portal Venous"])
            self.assertEqual(tri_info["window_label"], "Liver W:150 / L:30")

            rep = validate_structured_report_dict(
                {
                    "technique": "3D Triphasic CT Chest/Abdomen",
                    "clinical_indication": "Multi-organ oncology staging.",
                    "findings": "**Liver:** Focal right-lobe lesion.",
                    "impression": ["Focal hepatic mass requiring multiphasic correlation."],
                    "uncertainty_and_limitations": "Verify measurements on PACS.",
                }
            ).to_dict()
            html_out = build_draft_report_html(
                report=rep,
                measurements_payload={
                    "study_metadata": {"modality": "CT", "detected_contrast_phase": "portal_venous / venous"},
                    "measurement": {"model_name": "TotalSegmentator", "prompt": "liver", "detected": True, "volume_cc": 1450.0, "max_diameter_mm": 210.0},
                },
                consensus={"inter_model_agreement": {"overall_agreement_state": "HIGH_CONFIDENCE_MULTI_MODEL"}},
                audit_log={"numeric_guard_status": "PASSED", "timestamp_utc": "2026-12-12T08:30:00Z"},
                key_slices_png=key_png,
                organ_panel=panel,
                stage4_classifications=s4_payload,
                multiphase_lesion_png=tri_png,
                multiphase_lesion_caption=tri_info["caption"],
                finding_gallery=gallery,
            )

            embedded_uris = re.findall(r"data:image/png;base64,[A-Za-z0-9+/=]+", html_out)
            unique_uris = set(embedded_uris)
            self.assertGreaterEqual(len(unique_uris), 4)
            self.assertEqual(len(unique_uris), 6)  # 1 orthogonal + 1 triphasic + 4 finding panels
            self.assertIn("finding-gallery", html_out)
            self.assertIn("grid-template-columns: repeat(2", html_out)
            self.assertIn("page-break-inside: avoid", html_out)
            self.assertIn("Z=8", html_out)
            self.assertIn("Z=15", html_out)
            self.assertIn("Z=6", html_out)
            self.assertIn("38.5 mm", html_out)
            self.assertIn("22.40 cc", html_out)
            self.assertIn("42.0 HU", html_out)
            self.assertIn("Non-Contrast | Arterial | Portal Venous", html_out)


if __name__ == "__main__":
    unittest.main(verbosity=2)
