"""
Regression Test Suite for OmniRad SI v4.1.1 Live T4 Debug & Clinical Hardening Patch
(`tests/test_v41_live_debug_fixes.py`).

Pure-Python + Pillow + Pydantic (zero GPU/numpy/torch/scipy required):
  1. Fix 1 — Doubled Z-coordinate indexing on breast/heuristic candidates & strict Z-bounds clamping.
  2. Fix 2 — Normal fibroglandular breast parenchyma suppression, per-side cap, and priority ranking.
  3. Fix 3 — Verifier polarity contradiction guard (`VERIFIED_FINDING` -> `LIKELY_ARTIFACT`).
  4. Fix 4 — Stage 3/4 pathology enters unified `v4_candidates` & never auto-stamps `VERIFIED_FINDING`.
  5. Fix 5 — Per-pass vs. cumulative slice budget in `run_regional_verification_passes`.
  6. Fix 6 — Pulmonary nodule Lung-RADS/Fleischner 1.5 mm growth, category preference & artifact filter.
  7. Fix 7 — Clinical context surgery/oncology regexes + multi-sentence `[#finding_id]` provenance.
  8. Fix 8 — Merlin `generate_report=False` default, `PIPELINE_VERSION == "4.1.1"`, `ROUTINE_CAP_REVIEW`.
"""

from __future__ import annotations

import array
import json
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


def _make_vol(nx: int, ny: int, nz: int, fill: float = 0.0) -> List[List[List[float]]]:
    return [[[float(fill) for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]


def _make_int_vol(nx: int, ny: int, nz: int, fill: int = 0) -> List[List[List[int]]]:
    return [[[int(fill) for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]


class TestV411LiveDebugFixes(unittest.TestCase):
    def test_fix1_no_doubled_z_index_and_strict_z_bounds(self) -> None:
        from pipeline.detectors.hu_candidate_adapter import DeterministicHUCandidateDetector
        from pipeline.schemas import CandidateFinding, NativeVolumeRef
        from pipeline.visualize import extract_candidate_rgb_slab

        # Coarse (239, 239, 290) @ 2.0 mm vs native (512, 512, 580) @ 1.0 mm
        coarse_aff = [
            [2.0, 0.0, 0.0, 0.0],
            [0.0, 2.0, 0.0, 0.0],
            [0.0, 0.0, 2.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
        native_aff = [
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
        native_ref = NativeVolumeRef(
            series_uid="SER_T4",
            memmap_path="nonexistent_memmap.bin",
            nifti_path=None,
            shape_xyz=(512, 512, 580),
            spacing_mm=(1.0, 1.0, 1.0),
            affine_4x4=native_aff,
        )
        organ_panel = {
            "organs": {"liver": {}},
            "hepatic_mass_findings": [
                {
                    "subregion": "right hepatic lobe",
                    "slice_index": 214,
                    "bbox_xyz": [80, 96, 80, 96, 210, 218],
                    "centroid_voxel": [88.0, 88.0, 214.0],
                    "max_3d_diameter_mm": 32.0,
                    "volume_cc": 12.0,
                    "mean_hu": 42.0,
                }
            ],
        }
        out = DeterministicHUCandidateDetector().detect(
            native_ref=native_ref,
            organ_label_map_coarse=None,
            coarse_affine=coarse_aff,
            coarse_shape_xyz=(239, 239, 290),
            context={"module": "cap", "organ_panel": organ_panel, "coarse_spacing_mm": (2.0, 2.0, 2.0)},
        )
        hep = next(c for c in out.candidates if c.source_detector == "det_hu_hepatic_mass")
        self.assertIn("z214", hep.finding_id)
        self.assertNotIn("z428", hep.finding_id)
        self.assertEqual(hep.peak_z_coarse, 214)
        self.assertIsNotNone(hep.peak_z_native)
        self.assertTrue(0 <= int(hep.peak_z_coarse) < 290)
        self.assertTrue(0 <= int(hep.peak_z_native) < 580)

        # Verify slab extraction clamps strictly to coarse_nz when coarse_volume_hu is supplied
        with tempfile.TemporaryDirectory() as td:
            mm_path = Path(td) / "native.f32"
            nx_n, ny_n, nz_n = 8, 8, 40
            buf = array.array("f", [40.0] * (nx_n * ny_n * nz_n))
            mm_path.write_bytes(buf.tobytes())
            nat_small = NativeVolumeRef(
                series_uid="SER_SMALL",
                memmap_path=str(mm_path),
                nifti_path=None,
                shape_xyz=(nx_n, ny_n, nz_n),
                spacing_mm=(1.0, 1.0, 1.0),
                affine_4x4=native_aff,
            )
            coarse_small = _make_vol(4, 4, 20, fill=40.0)
            cand = CandidateFinding(
                finding_id="thorax_breast_mass_z15_1",
                region="thorax_breast_axilla",
                series_uid="SER_SMALL",
                source_detector="det_hu_breast_mass",
                finding_type="breast mass",
                anatomical_location="left breast",
                bbox_xyz_coarse=(0, 3, 0, 3, 14, 16),
                bbox_xyz_native=(0, 7, 0, 7, 28, 32),
                peak_z_coarse=15,
                peak_z_native=30,
            )
            slab = extract_candidate_rgb_slab(
                candidate=cand,
                native_ref=nat_small,
                coarse_volume_hu=coarse_small,
                slab_slices=5,
                panel_size=32,
            )
            self.assertEqual(slab["source_space"], "native_memmap")
            self.assertTrue(all(0 <= z < 20 for z in slab["slice_indices"]))
            self.assertEqual(slab["native_slice_indices"], [28, 29, 30, 31, 32])

    def test_fix2_fibroglandular_breast_suppression_and_priority_ranking(self) -> None:
        from pipeline.detectors.hu_candidate_adapter import _screen_breast_focal_masses
        from pipeline.schemas import CandidateFinding
        from pipeline.visualize import prioritize_and_cap_region_candidates

        # Build a breast mask filled with diffuse normal fibroglandular tissue (~33 HU)
        # exceeding 65 mm diameter and 50 cc volume -> MUST be suppressed
        nx, ny, nz = 20, 14, 14
        vol_hu = _make_vol(nx, ny, nz, fill=-90.0)
        atlas = _make_int_vol(nx, ny, nz, fill=0)
        for x in range(1, 19):
            for y in range(1, 12):
                for z in range(1, 12):
                    atlas[x][y][z] = 19  # left breast
                    vol_hu[x][y][z] = 33.0  # diffuse normal fibroglandular parenchyma

        hits_diffuse = _screen_breast_focal_masses(vol_hu, atlas, coarse_spacing_mm=(4.0, 4.0, 4.0))
        self.assertEqual(hits_diffuse, [])

        # Now place 4 compact high-contrast focal nodules inside adipose (-90 HU) right breast -> capped at <= 2
        atlas2 = _make_int_vol(24, 12, 12, fill=0)
        vol2 = _make_vol(24, 12, 12, fill=-90.0)
        for x in range(1, 23):
            for y in range(1, 11):
                for z in range(1, 11):
                    atlas2[x][y][z] = 20
        for bx in (2, 7, 12, 17):
            for x in range(bx, bx + 2):
                for y in range(4, 6):
                    for z in range(4, 6):
                        vol2[x][y][z] = 55.0 + bx  # 8 vox * 0.064 cc = 0.512 cc @ 4mm spacing

        hits_focal = _screen_breast_focal_masses(
            vol2, atlas2, coarse_spacing_mm=(4.0, 4.0, 4.0), min_volume_cc=0.25, max_heuristic_breast_candidates_per_side=2
        )
        self.assertLessEqual(len(hits_focal), 2)
        self.assertGreaterEqual(len(hits_focal), 1)

        # Verify priority ordering: dedicated 3D detector > stage3_4_pathology > det_hu_chest_screen > det_hu_breast_mass
        c_breast = CandidateFinding(
            finding_id="tb_1", region="thorax_breast_axilla", series_uid="S1",
            source_detector="det_hu_breast_mass", finding_type="breast mass",
            anatomical_location="left breast", max_3d_diameter_mm=45.0,
        )
        c_chest = CandidateFinding(
            finding_id="tc_1", region="thorax_breast_axilla", series_uid="S1",
            source_detector="det_hu_chest_screen", finding_type="pulmonary density screen",
            anatomical_location="left lung", max_3d_diameter_mm=10.0,
        )
        c_s34 = CandidateFinding(
            finding_id="ts_1", region="thorax_breast_axilla", series_uid="S1",
            source_detector="stage3_4_pathology_detector", finding_type="lung consolidation",
            anatomical_location="left upper lobe", max_3d_diameter_mm=14.4,
        )
        c_monai = CandidateFinding(
            finding_id="tm_1", region="thorax_breast_axilla", series_uid="S1",
            source_detector="monai_lung_nodule_ct_detection", finding_type="pulmonary nodule",
            anatomical_location="right upper lobe", max_3d_diameter_mm=8.0, raw_score=0.82,
        )
        selected, deferred = prioritize_and_cap_region_candidates(
            [c_breast, c_chest, c_s34, c_monai], region="thorax_breast_axilla", max_candidates=3
        )
        sel_ids = [c.finding_id for c in selected]
        self.assertEqual(sel_ids, ["tm_1", "ts_1", "tc_1"])
        self.assertEqual([c.finding_id for c in deferred], ["tb_1"])

    def test_fix3_verifier_polarity_contradiction_guard(self) -> None:
        from pipeline.schemas import CandidateFinding
        from pipeline.vlm.medgemma2_vlm import parse_candidate_verification_output

        c_bone = CandidateFinding(
            finding_id="pelvis_bone_sclerotic_focus_z83_2",
            region="pelvis_bones", series_uid="S1",
            source_detector="det_hu_bone_screen", finding_type="bone sclerotic focus",
            anatomical_location="pelvis", peak_z_coarse=83,
        )
        r_bone = parse_candidate_verification_output(
            raw_text=json.dumps({
                "verifier_status": "VERIFIED_FINDING",
                "confidence": 0.95,
                "clinical_description": "The pelvic bones appear unremarkable. No sclerotic foci are identified in the visualized pelvic bones.",
            }),
            candidate=c_bone, verifier_model_id="mock-mg2", slice_indices_inspected=[83], tokens_per_slice=70,
        )
        self.assertEqual(r_bone.verifier_status, "LIKELY_ARTIFACT")
        self.assertEqual(r_bone.artifact_subtype, "verifier_negation_override")

        c_breast = CandidateFinding(
            finding_id="thorax_breast_mass_z214_1",
            region="thorax_breast_axilla", series_uid="S1",
            source_detector="det_hu_breast_mass", finding_type="breast mass",
            anatomical_location="left breast", peak_z_coarse=214,
        )
        r_breast = parse_candidate_verification_output(
            raw_text=json.dumps({
                "verifier_status": "VERIFIED_FINDING",
                "confidence": 0.88,
                "clinical_description": "Soft-tissue attenuation consistent with breast tissue.",
            }),
            candidate=c_breast, verifier_model_id="mock-mg2", slice_indices_inspected=[214], tokens_per_slice=70,
        )
        self.assertEqual(r_breast.verifier_status, "LIKELY_ARTIFACT")
        self.assertEqual(r_breast.artifact_subtype, "fibroglandular_parenchyma")

        c_lung = CandidateFinding(
            finding_id="thorax_lung_nodule_z193_1",
            region="thorax_breast_axilla", series_uid="S1",
            source_detector="stage3_4_pathology_detector", finding_type="lung nodule",
            anatomical_location="left upper lobe", peak_z_coarse=193,
        )
        r_lung = parse_candidate_verification_output(
            raw_text=json.dumps({
                "verifier_status": "VERIFIED_FINDING",
                "confidence": 0.91,
                "clinical_description": "Discrete 14.4 mm spiculated pulmonary nodule in left upper lobe.",
            }),
            candidate=c_lung, verifier_model_id="mock-mg2", slice_indices_inspected=[193], tokens_per_slice=70,
        )
        self.assertEqual(r_lung.verifier_status, "VERIFIED_FINDING")
        self.assertIsNone(r_lung.artifact_subtype)

    def test_fix4_stage34_pathology_enters_candidates_and_never_autostamps_verified(self) -> None:
        from pipeline.detectors.hu_candidate_adapter import DeterministicHUCandidateDetector
        from pipeline.report_drafter import build_verified_impression
        from pipeline.stage4_classification import classify_verified_lesion

        cls_out = classify_verified_lesion(
            lesion_group={
                "prompt": "lung nodule",
                "anatomical_subregion": "left upper lobe",
                "slice_index": 193,
                "max_3d_diameter_mm": 17.6,
                "total_volume_cc": 1.8,
                "mean_hu": -15.0,
            }
        )
        self.assertEqual(cls_out["verifier_status"], "UNVERIFIED_CANDIDATE")
        self.assertNotEqual(cls_out["verifier_status"], "VERIFIED_FINDING")

        s4_items = [
            cls_out,
            {
                "finding_name": "lung consolidation",
                "lesion_category": "pulmonary_nodule_or_consolidation",
                "subregion_location": "right lower lobe",
                "slice_index": 160,
                "largest_diameter_mm": 14.4,
                "total_volume_cc": 2.4,
                "mean_hu": -120.0,
                "verifier_status": "UNVERIFIED_CANDIDATE",
            },
        ]
        det_out = DeterministicHUCandidateDetector().detect(
            native_ref=None,
            organ_label_map_coarse=None,
            coarse_shape_xyz=(239, 239, 290),
            context={"module": "cap", "organ_panel": {"organs": {}}, "stage4_findings": s4_items},
        )
        s34_cands = [c for c in det_out.candidates if c.source_detector == "stage3_4_pathology_detector"]
        self.assertEqual(len(s34_cands), 2)
        self.assertTrue(all(c.region == "thorax_breast_axilla" for c in s34_cands))

        imp = build_verified_impression(triage_priority="ROUTINE_CAP_REVIEW", pathology_findings=s4_items)
        self.assertTrue(any("Candidate finding (verify on PACS)" in ln for ln in imp))
        self.assertFalse(any("Verified finding" in ln for ln in imp))

    def test_fix5_per_pass_slice_budget_evaluates_all_capped_candidates(self) -> None:
        from PIL import Image
        from pipeline.schemas import CandidateFinding
        from pipeline.vlm.medgemma2_vlm import MedGemma2VLM

        img = Image.new("RGB", (32, 32), (80, 80, 80))
        cands: List[CandidateFinding] = []
        slabs = {}
        for i in range(1, 7):
            fid = f"thorax_nod_{i}"
            cands.append(
                CandidateFinding(
                    finding_id=fid, region="thorax_breast_axilla", series_uid="S1",
                    source_detector="monai_lung_nodule_ct_detection", finding_type="pulmonary nodule",
                    anatomical_location="left lung", peak_z_coarse=100 + i,
                )
            )
            slabs[fid] = {
                "rgb_pil_pairs": [(img, f"SLICE {k}") for k in range(5)],
                "slice_indices": [98 + k for k in range(5)],
            }
        packages = {
            "thorax_breast_axilla": {
                "selected_candidates": cands,
                "deferred_candidates": [],
                "candidate_slabs": slabs,
                "regional_context": {},
                "max_slices_per_pass": 12,
            }
        }
        vlm = MedGemma2VLM(profile="colab_t4", mode="cap", max_soft_tokens=70)
        res = vlm.run_regional_verification_passes(
            regional_packages=packages,
            generate_fn=lambda _p, _t, _c: json.dumps({
                "verifier_status": "VERIFIED_FINDING",
                "confidence": 0.9,
                "clinical_description": "Discrete pulmonary nodule verified.",
            }),
        )
        reg_sum = res["region_summaries"]["thorax_breast_axilla"]
        self.assertEqual(reg_sum["verified_count"], 6)
        self.assertEqual(reg_sum["skipped_count"], 0)
        self.assertLessEqual(reg_sum["max_single_pass_slices"], 12)
        self.assertEqual(reg_sum["slices_used"], 30)

    def test_fix6_lung_nodule_15mm_growth_category_preference_and_artifact_exclusion(self) -> None:
        from pipeline.attribute_embedder import AttributeAwareFindingEmbedder
        from pipeline.longitudinal_compare import compare_longitudinal_report_only, compute_recist_delta
        from pipeline.schemas import FindingAttributeRecord

        # 1. Lung nodule 11.0 -> 14.42 mm (+3.42 mm) => ENLARGING under lung_rads_fleischner_1.5mm
        pri_lung = FindingAttributeRecord(
            finding_id="pri_n1", organ="lung", laterality="left", finding_category="nodule",
            max_diameter_mm=11.0, study_date="2026-06-01", source="prior_report_text",
        )
        cur_lung = FindingAttributeRecord(
            finding_id="cur_n1", organ="lung", laterality="left", finding_category="nodule",
            max_diameter_mm=14.42, study_date="2026-12-01", certainty_status="VERIFIED_FINDING",
        )
        d_lung = compute_recist_delta(cur_lung, pri_lung)
        self.assertEqual(d_lung.status, "ENLARGING")
        self.assertEqual(d_lung.growth_criteria, "lung_rads_fleischner_1.5mm")

        # Solid-organ liver lesion 30.0 -> 33.0 mm (+3.0 mm, +10%) => STABLE under RECIST 1.1
        pri_liv = FindingAttributeRecord(
            finding_id="pri_l1", organ="liver", laterality="right", finding_category="mass",
            max_diameter_mm=30.0, study_date="2026-06-01", source="prior_report_text",
        )
        cur_liv = FindingAttributeRecord(
            finding_id="cur_l1", organ="liver", laterality="right", finding_category="mass",
            max_diameter_mm=33.0, study_date="2026-12-01", certainty_status="VERIFIED_FINDING",
        )
        d_liv = compute_recist_delta(cur_liv, pri_liv)
        self.assertEqual(d_liv.status, "STABLE")
        self.assertEqual(d_liv.growth_criteria, "recist_1_1")

        # 2. Category matching preference: prior nodule matches current nodule over current consolidation
        cur_cons = FindingAttributeRecord(
            finding_id="cur_c1", organ="lung", laterality="left", finding_category="consolidation",
            max_diameter_mm=17.6, study_date="2026-12-01", certainty_status="VERIFIED_FINDING",
        )
        cur_art = FindingAttributeRecord(
            finding_id="cur_art1", organ="breast", laterality="left", finding_category="mass",
            max_diameter_mm=40.0, certainty_status="LIKELY_ARTIFACT",
        )
        emb = AttributeAwareFindingEmbedder()
        s_nod = emb.compute_similarity(pri_lung, cur_lung)["similarity"]
        s_con = emb.compute_similarity(pri_lung, cur_cons)["similarity"]
        self.assertGreater(s_nod, s_con)

        # 3. LIKELY_ARTIFACT current finding excluded from NEW deltas
        long_out = compare_longitudinal_report_only([cur_nod := cur_lung, cur_cons, cur_art], [pri_lung])
        matched = next(d for d in long_out["deltas"] if d["prior_finding_id"] == "pri_n1")
        self.assertEqual(matched["current_finding_id"], cur_nod.finding_id)
        self.assertEqual(matched["status"], "ENLARGING")
        self.assertFalse(any(d.get("current_finding_id") == "cur_art1" for d in long_out["deltas"]))

    def test_fix7_clinical_context_surgery_extraction_and_multisentence_evidence_gate(self) -> None:
        from pipeline.clinical_context import ingest_clinical_context
        from pipeline.evidence_gate import build_evidence_registry, enforce_evidence_gate
        from pipeline.schemas import CandidateFinding

        ctx = ingest_clinical_context(
            indication="Lumpectomy of left breast done on 14 August 2026; follow-up contrast-enhanced CAP CT."
        )
        self.assertTrue(ctx["breast_oncology_detected"])
        self.assertEqual(len(ctx["prior_surgeries"]), 1)
        self.assertEqual(ctx["prior_surgeries"][0]["procedure_type"], "lumpectomy")
        self.assertEqual(ctx["prior_surgeries"][0]["laterality"], "left")
        self.assertEqual(ctx["prior_surgeries"][0]["date"], "2026-08-14")
        self.assertGreaterEqual(len(ctx["oncology_history"]), 1)
        self.assertIn("Indication:", ctx["vlm_prompt_context"])
        self.assertIn("2026-08-14", ctx["vlm_prompt_context"])

        c_nod = CandidateFinding(
            finding_id="thorax_nod_1", region="thorax_breast_axilla", series_uid="S1",
            source_detector="stage3_4_pathology_detector", finding_type="lung nodule",
            anatomical_location="left upper lobe", peak_z_coarse=193,
            max_3d_diameter_mm=14.4, volume_cc=1.2, mean_hu=-20.0,
        )
        reg = build_evidence_registry(
            series_uid="S1",
            v4_candidates=[c_nod],
            v4_verifications={"verifications_by_id": {"thorax_nod_1": {"verifier_status": "VERIFIED_FINDING"}}},
        )
        report = {
            "findings": (
                "- [#thorax_nod_1] Discrete 14.4 mm nodule in left upper lobe. "
                "Adjacent pleura shows mild tethering without effusion.\n"
                "Spiculated 22.0 mm right breast mass noted."
            ),
            "impression": ["1. [#thorax_nod_1] Left upper lobe nodule (14.4 mm)."],
        }
        gated, ev_res = enforce_evidence_gate(report, reg, strict_mode=False)
        self.assertIn("Discrete 14.4 mm nodule", gated["findings"])
        self.assertIn("Adjacent pleura shows mild tethering", gated["findings"])
        self.assertNotIn("right breast mass", gated["findings"])
        self.assertEqual(ev_res.quarantined_count, 1)

    def test_fix8_merlin_report_gen_disabled_by_default_and_v411_cap_priority(self) -> None:
        from pipeline.run_end_to_end import PIPELINE_VERSION, compute_abdomen_triage_priority
        from pipeline.vlm.merlin_3d import Merlin3DModel

        self.assertFalse(Merlin3DModel().generate_report)
        self.assertEqual(PIPELINE_VERSION, "4.1.1")
        self.assertEqual(
            compute_abdomen_triage_priority({"classified_findings": []}, {}, module="cap"),
            "ROUTINE_CAP_REVIEW",
        )
        self.assertEqual(
            compute_abdomen_triage_priority({"classified_findings": []}, {}, module="abdomen"),
            "ROUTINE_ABDOMEN_REVIEW",
        )


if __name__ == "__main__":
    unittest.main()
