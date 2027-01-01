"""
Offline Pure-Python CPU Unit Tests for OmniRad SI v4.1 Wave 1.1 Hotfixes (`tests/test_v40_wave1_hotfix.py`).

Covers all 7 live Tesla T4 validation fixes:
  1. Live-measured T4 ceilings (`colab_t4` 70 -> 12, 140 -> 6) + runtime efficiency config
  2. Lightweight `pipeline/resource_guard.py` monitor & leak warning telemetry
  3. Contrast-phase `UNABLE_TO_ASSESS` reconciliation (strips stale `CONTRAST_PHASE_INCOMPATIBLE`
     once HU phase detection confirms portal-venous/arterial)
  4. Hardened candidate verifier JSON prompt, truncated-JSON repair, KV fallback & `raw_output_preview`
  5. Report hygiene: negative multi-item sentences NOT over-quarantined, qualitative normal lines
     carry zero misleading `VERIFIED_FINDING` organ badges, and `regional_fallback_reviews` stay
     strictly out of primary `Findings` / `synthesized_regional_narrative`
  6. Canonical finding deduplication eliminating conflicting `#pf_01` + `#pf_02` badges
  7. Bilateral `breast.nii.gz` midline splitting (IDs 19/20) + complete `native_cache` teardown
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from typing import List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.adapters.totalsegmentator_adapter import split_bilateral_breast_mask
from pipeline.detectors.hu_candidate_adapter import deduplicate_canonical_findings
from pipeline.evidence_gate import build_evidence_registry, enforce_evidence_gate
from pipeline.ingest_preprocess import managed_native_cache
from pipeline.input_gate import (
    derive_input_gate_unable_flags,
    reconcile_contrast_phase_unable_flags,
    validate_study_input,
)
from pipeline.resource_guard import (
    configure_runtime_efficiency,
    stage_resource_monitor,
)
from pipeline.schemas import CandidateFinding, UnableToAssessFlag
from pipeline.visualize import preextract_all_v4_regional_packages
from pipeline.vlm.medgemma2_vlm import (
    MedGemma2VLM,
    build_candidate_verifier_prompt,
    load_vlm_ceiling_spec,
    parse_candidate_verification_output,
)


class TestV41Wave11Hotfixes(unittest.TestCase):
    def test_live_t4_ceilings_and_runtime_efficiency_config(self) -> None:
        t4_70 = load_vlm_ceiling_spec("colab_t4", 70)
        t4_140 = load_vlm_ceiling_spec("colab_t4", 140)
        self.assertEqual(t4_70["max_slices_per_pass"], 12)
        self.assertEqual(t4_70["slab_slices_per_candidate"], 5)
        self.assertEqual(t4_70["regional_context_slices"], 8)
        self.assertEqual(t4_140["max_slices_per_pass"], 6)
        self.assertEqual(t4_70["calibration_source"], "live_tesla_t4_2027_01_01")

        # Temporarily clear env vars to test setdefault behavior
        saved = {k: os.environ.pop(k, None) for k in ("OMP_NUM_THREADS", "PYTORCH_CUDA_ALLOC_CONF")}
        try:
            cfg = configure_runtime_efficiency(profile="colab_t4", cuda_active=True)
            self.assertEqual(cfg["cpu_threads"], 2)
            self.assertEqual(cfg["dataloader_num_workers"], 0)
            self.assertEqual(os.environ.get("OMP_NUM_THREADS"), "2")
            self.assertEqual(os.environ.get("PYTORCH_CUDA_ALLOC_CONF"), "expandable_segments:True")
        finally:
            for k, v in saved.items():
                if v is None:
                    os.environ.pop(k, None)
                else:
                    os.environ[k] = v

    def test_resource_guard_monitor_and_leak_warning(self) -> None:
        bucket: List[dict] = []
        with stage_resource_monitor("mock_stage", audit_bucket=bucket, ram_leak_warn_mb=99999.0):
            total = sum(range(1000))
            self.assertGreater(total, 0)
        self.assertEqual(len(bucket), 1)
        rec = bucket[0]
        self.assertEqual(rec["stage"], "mock_stage")
        for key in ("wall_sec", "ram_before_mb", "ram_peak_mb", "ram_after_mb", "vram_peak_alloc_mb", "vram_peak_reserved_mb", "vram_after_mb"):
            self.assertIn(key, rec)
        self.assertEqual(rec["warnings"], [])

        # Intentional leak check triggers warning when threshold is negative
        leak_bucket: List[dict] = []
        with stage_resource_monitor("leak_stage", audit_bucket=leak_bucket, ram_leak_warn_mb=-1.0):
            pass
        self.assertTrue(any("ram_leak_warning" in w for w in leak_bucket[0]["warnings"]))

    def test_reconcile_contrast_phase_removes_stale_noncontrast_flag(self) -> None:
        meta_nifti = {
            "Modality": "CT",
            "BodyPartExamined": "ABDOMEN",
            "SeriesDescription": "case_2608.nii.gz",
            "ImageType": "ORIGINAL\\PRIMARY\\AXIAL",
            "SliceThickness": 2.0,
            "ContrastBolusAgent": "",
            "slice_count": 120,
        }
        ood = validate_study_input("cap", meta_nifti)
        initial_flags = derive_input_gate_unable_flags(ood, "cap", spacing_mm=(0.8, 0.8, 2.0))
        self.assertTrue(any(f.reason_code == "CONTRAST_PHASE_INCOMPATIBLE" for f in initial_flags))

        # After HU phase detection confirms portal_venous, stale flag is stripped
        reconciled_pv = reconcile_contrast_phase_unable_flags(initial_flags, "portal_venous / venous")
        self.assertFalse(any(f["reason_code"] == "CONTRAST_PHASE_INCOMPATIBLE" for f in reconciled_pv))

        reconciled_art = reconcile_contrast_phase_unable_flags(initial_flags, "arterial")
        self.assertFalse(any(f["reason_code"] == "CONTRAST_PHASE_INCOMPATIBLE" for f in reconciled_art))

        # When HU phase detection confirms non_contrast, flag is preserved
        reconciled_nc = reconcile_contrast_phase_unable_flags(initial_flags, "non_contrast (plain)")
        self.assertTrue(any(f["reason_code"] == "CONTRAST_PHASE_INCOMPATIBLE" for f in reconciled_nc))

    def test_verifier_json_prompt_and_hardened_parser_recovery(self) -> None:
        cand = CandidateFinding(
            finding_id="thorax_pulm_z193_1",
            region="thorax_breast_axilla",
            series_uid="SE1",
            source_detector="det_hu_chest_screen",
            finding_type="pulmonary density",
            anatomical_location="right lung",
            peak_z_coarse=193,
            max_3d_diameter_mm=11.0,
            volume_cc=0.65,
            mean_hu=-220.0,
        )
        prompt = build_candidate_verifier_prompt(cand, clinical_indication="CAP staging")
        self.assertIn("NO markdown fences", prompt)
        self.assertIn("verifier_status", prompt)
        self.assertIn("35 words", prompt)

        # 1. Truncated JSON recovery
        trunc_res = parse_candidate_verification_output(
            raw_text='{"verifier_status": "VERIFIED_FINDING", "artifact_subtype": null, "clinical_description": "Discrete subpleural nodule',
            candidate=cand,
            verifier_model_id="mock-mg2",
            slice_indices_inspected=[191, 192, 193],
            tokens_per_slice=70,
        )
        self.assertEqual(trunc_res.verifier_status, "VERIFIED_FINDING")
        self.assertIn("subpleural nodule", trunc_res.clinical_description)

        # 2. Key-value prose fallback recovery
        kv_res = parse_candidate_verification_output(
            raw_text='verifier_status: LIKELY_ARTIFACT\nartifact_subtype: pulmonary_vessel\nconfidence: 0.84\nclinical_description: "Normal branching vessel."',
            candidate=cand,
            verifier_model_id="mock-mg2",
            slice_indices_inspected=[193],
            tokens_per_slice=70,
        )
        self.assertEqual(kv_res.verifier_status, "LIKELY_ARTIFACT")
        self.assertEqual(kv_res.artifact_subtype, "pulmonary_vessel")
        self.assertEqual(kv_res.verifier_raw_score, 0.84)

        # 3. Unparseable garbage retains raw_output_preview
        bad_raw = "Totally unparseable model ramble about axial slices " * 10
        bad_res = parse_candidate_verification_output(
            raw_text=bad_raw,
            candidate=cand,
            verifier_model_id="mock-mg2",
            slice_indices_inspected=[193],
            tokens_per_slice=70,
        )
        self.assertEqual(bad_res.verifier_status, "INDETERMINATE")
        self.assertIsNotNone(bad_res.raw_output_preview)
        self.assertEqual(len(bad_res.raw_output_preview), 300)

    def test_report_hygiene_negative_sentences_fallback_isolation_and_badge_precision(self) -> None:
        coarse = [[[40.0 for _ in range(8)] for _ in range(6)] for _ in range(6)]
        ceiling = load_vlm_ceiling_spec("colab_t4", 70)
        pkgs = preextract_all_v4_regional_packages(
            candidates=[],
            regions=("thorax_breast_axilla",),
            native_ref=None,
            coarse_volume_hu=coarse,
            organ_panel=None,
            ceiling_spec=ceiling,
            panel_size=32,
        )
        uta = [
            UnableToAssessFlag(
                region="thorax_breast_axilla",
                reason_code="UNSEGMENTED_ANATOMY",
                detail="Breasts missing.",
            )
        ]
        vlm = MedGemma2VLM(profile="colab_t4", mode="cap", max_soft_tokens=70)
        out = vlm.run_regional_verification_passes(
            regional_packages=pkgs,
            unable_to_assess=uta,
            generate_fn=lambda p, pr, ctx: "**Slice 1 (Z=5):** Possible subtle skin thickening noted.",
        )
        # Unverified regional fallback MUST NOT leak into synthesized_regional_narrative
        self.assertNotIn("Unsegmented Regional Review", out["synthesized_regional_narrative"])
        self.assertNotIn("Slice 1", out["synthesized_regional_narrative"])
        self.assertEqual(len(out["regional_fallback_reviews"]), 1)

        registry = build_evidence_registry(
            series_uid="SE1",
            organ_panel={"organs": {"lung_right": {"volume_cc": 2100.0, "max_3d_diameter_mm": 240.0, "mean_hu": -820.0}}},
        )
        raw_rep = {
            "findings": (
                "There are no obvious masses, skin thickening, or significant architectural distortion. "
                "The lung parenchyma appears clear. "
                "Malformed verifier output; deterministic detector metrics preserved."
            ),
            "impression": ["1. No acute abnormality identified."],
            "pathology_findings": [],
        }
        gated, ev_res = enforce_evidence_gate(
            raw_rep,
            registry,
            strict_mode=False,
            regional_fallback_reviews=out["regional_fallback_reviews"],
        )
        # Negative multi-item sentence stays in primary findings
        self.assertIn("no obvious masses, skin thickening, or significant architectural distortion", gated["findings"])
        # Qualitative clear lung sentence carries NO misleading [#org_lung_right VERIFIED_FINDING] badge
        for sent in gated["evidence_linked_sentences"]:
            if "appears clear" in sent["text"].lower():
                self.assertEqual(len(sent["evidence_links"]), 0)
            if "malformed verifier output" in sent["text"].lower():
                self.assertEqual(len(sent["evidence_links"]), 0)
        # Fallback review quarantined cleanly ONCE without ** markdown
        self.assertEqual(len(gated["unverified_vlm_notes"]), 1)
        self.assertNotIn("**", gated["unverified_vlm_notes"][0]["text"])
        self.assertEqual(ev_res.quarantined_count, 1)

    def test_canonical_finding_deduplication_eliminates_split_pf01_pf02(self) -> None:
        v4_cand = CandidateFinding(
            finding_id="abd_hep_z24_1",
            region="abdomen",
            series_uid="SE1",
            source_detector="det_hu_hepatic_mass",
            finding_type="focal hepatic mass",
            anatomical_location="right hepatic lobe",
            peak_z_coarse=24,
            max_3d_diameter_mm=40.0,
            volume_cc=28.5,
            mean_hu=42.0,
        )
        s4_dup = {
            "finding_id": "pf_01",
            "finding_name": "focal hepatic mass",
            "subregion_location": "right hepatic lobe",
            "slice_index": 25,
            "largest_diameter_mm": 40.0,
            "total_volume_cc": 28.5,
            "mean_hu": 42.0,
            "consensus_tier": "VERIFIED_FINDING",
            "supporting_models": ["nnU-Net v2"],
        }
        pf_dup = {
            "finding_id": "pf_02",
            "finding_name": "hepatic mass",
            "anatomical_location": "right hepatic lobe",
            "slice_index": 24,
            "verifier_status": "INDETERMINATE",
            "supporting_models": ["HU Gate"],
        }
        res = deduplicate_canonical_findings(
            candidates=[v4_cand],
            stage4_findings=[s4_dup],
            pathology_findings=[pf_dup],
            verifications_by_id={"abd_hep_z24_1": {"verifier_status": "VERIFIED_FINDING"}},
        )
        canon = res["canonical_findings"]
        self.assertEqual(len(canon), 1)
        self.assertEqual(canon[0]["finding_id"], "abd_hep_z24_1")
        self.assertEqual(canon[0]["verifier_status"], "VERIFIED_FINDING")
        self.assertEqual(res["id_alias_map"]["pf_01"], "abd_hep_z24_1")
        self.assertEqual(res["id_alias_map"]["pf_02"], "abd_hep_z24_1")
        self.assertIn("nnU-Net v2", canon[0]["supporting_models"])

    def test_bilateral_breast_mask_midline_split_and_complete_native_cache_teardown(self) -> None:
        # Pure-Python 3D bilateral single-label mask (shape 8x4x4)
        mask = [[[0 for _ in range(4)] for _ in range(4)] for _ in range(8)]
        for y in range(2):
            for z in range(2):
                mask[1][y][z] = 1  # left side (x < 4)
                mask[6][y][z] = 1  # right side (x >= 4)
        split_m, mapped = split_bilateral_breast_mask(mask)
        self.assertEqual(mapped, ["breast_left", "breast_right"])
        self.assertEqual(split_m[1][0][0], 19)
        self.assertEqual(split_m[6][0][0], 20)

        # Complete native_cache directory removal on context exit
        with tempfile.TemporaryDirectory() as tmp:
            temp_root = Path(tmp)
            with managed_native_cache(temp_dir=temp_root, run_tag="test_run", profile="colab_t4") as cdir:
                self.assertTrue(cdir.is_dir())
                (cdir / "dummy.f32.mmap").write_bytes(b"\x00" * 64)
            self.assertFalse((temp_root / "native_cache").exists())


if __name__ == "__main__":
    unittest.main()
