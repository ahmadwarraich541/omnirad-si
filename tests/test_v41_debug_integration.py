"""
Deep Debugging & End-to-End Integration Audit Tests for OmniRad SI v4.1.0
(`tests/test_v41_debug_integration.py`).

Pure-Python + Pillow + Pydantic (zero GPU/numpy/torch/scipy required):
  1. MedGemma 2 messy real-world output stress tests (`<unused94>thought`, `<thought>`,
     markdown fences, trailing commas, single-quoted dicts, 224-token truncation,
     unclosed thought / empty verdict `raw_output_preview`, clinical context prompt injection).
  2. TotalSegmentator `breasts` IDs `19/20` & `merge_canonical_organ_atlases` non-overwrite +
     focal breast mass candidate detection.
  3. Coarse ML-Decoder pure-Python 32-feature parity, `None` volume/feature refusal,
     checkpoint unwrapping/validation, and `--operating-point` recall filtering.
  4. Full unmocked glue integration test:
     `extract_multi_organ_biomarker_panel` -> `DeterministicHUCandidateDetector` ->
     `MedGemma2VLM.run_regional_verification_passes` (messy thinking-tagged outputs) ->
     `deduplicate_canonical_findings` -> `generate_finding_visual_gallery` +
     `reconcile_gallery_finding_ids` -> `ingest_clinical_context` + prior report ->
     `compare_longitudinal_report_only` (laterality gate, signed RECIST %, RESOLVED) ->
     `reconcile_contrast_phase_unable_flags` -> `build_evidence_registry` ->
     `enforce_evidence_gate` -> `enforce_numeric_guard` -> `build_draft_report_html`
     (both maximally populated AND empty/None optional inputs).
  5. Zero heavy Wave 2 imports (`unigradicon`, `sentence_transformers`, `peft`,
     `torchaudio`, `voxtell`) on standard `pipeline.run_end_to_end` import.
"""

from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class TestMedGemma2MessyOutputStress(unittest.TestCase):
    def _sample_candidate(self) -> Any:
        from pipeline.schemas import CandidateFinding

        return CandidateFinding(
            finding_id="abd_hep_042_01",
            region="abdomen",
            series_uid="SER1",
            source_detector="det_hu_hepatic_mass",
            finding_type="focal hepatic mass",
            anatomical_location="right hepatic lobe",
            peak_z_coarse=42,
            max_3d_diameter_mm=24.0,
            volume_cc=6.5,
            mean_hu=42.0,
        )

    def test_messy_verifier_outputs_matrix(self) -> None:
        from pipeline.vlm.medgemma2_vlm import parse_candidate_verification_output

        cand = self._sample_candidate()

        # 1. <unused94> thought containing decoy JSON before real JSON
        raw_1 = (
            '<unused94>\nthought\nSuppose {"verifier_status": "LIKELY_ARTIFACT"}? No, true mass.'
            '<unused95>{"verifier_status": "VERIFIED_FINDING", "confidence": 0.93, '
            '"clinical_description": "Hypodense right hepatic mass."}'
        )
        r1 = parse_candidate_verification_output(raw_1, cand, "mg2", [40, 42, 44], 70)
        self.assertEqual(r1.verifier_status, "VERIFIED_FINDING")
        self.assertAlmostEqual(float(r1.verifier_raw_score or 0.0), 0.93, places=2)
        self.assertIn("Hypodense right hepatic mass", r1.clinical_description)
        self.assertIsNotNone(r1.thinking_trace)

        # 2. <thought>...</thought> + prose + ```json fence + trailing comma
        raw_2 = (
            '<thought>Draft {"verdict": "LIKELY_ARTIFACT"}</thought>\n'
            'Here is the JSON:\n```json\n'
            '{"verifier_status": "VERIFIED_FINDING", "confidence": 0.89, '
            '"clinical_description": "Confirmed hepatic lesion.",}\n```\nDone.'
        )
        r2 = parse_candidate_verification_output(raw_2, cand, "mg2", [42], 70)
        self.assertEqual(r2.verifier_status, "VERIFIED_FINDING")
        self.assertAlmostEqual(float(r2.verifier_raw_score or 0.0), 0.89, places=2)

        # 3. Single-quoted Pythonic dict
        raw_3 = (
            "{'verifier_status': 'LIKELY_ARTIFACT', 'artifact_subtype': None, "
            "'confidence': 0.85, 'clinical_description': 'Normal pulmonary vessel branch.'}"
        )
        r3 = parse_candidate_verification_output(raw_3, cand, "mg2", [42], 70)
        self.assertEqual(r3.verifier_status, "LIKELY_ARTIFACT")
        self.assertEqual(r3.artifact_subtype, "other_artifact")

        # 4. Mid-sentence truncated JSON at 224-token cutoff
        raw_4 = (
            '{"verifier_status": "VERIFIED_FINDING", "artifact_subtype": null, '
            '"confidence": 0.81, "clinical_description": "Focal hypodense lesion in right hepatic lobe compat'
        )
        r4 = parse_candidate_verification_output(raw_4, cand, "mg2", [42], 70)
        self.assertEqual(r4.verifier_status, "VERIFIED_FINDING")
        self.assertIn("Focal hypodense lesion", r4.clinical_description)

        # 5. Unclosed thought consuming entire token budget -> INDETERMINATE + preview
        raw_5 = "<unused94>thought Still reasoning about subcapsular contour at token cap..."
        r5 = parse_candidate_verification_output(raw_5, cand, "mg2", [42], 70)
        self.assertEqual(r5.verifier_status, "INDETERMINATE")
        self.assertTrue(r5.raw_output_preview)
        self.assertIn("TRUNCATED_IN_THOUGHT", r5.raw_output_preview or "")

        # 6. Malformed dict missing verdict -> INDETERMINATE + preview
        r6 = parse_candidate_verification_output('{"foo": "bar"}', cand, "mg2", [42], 70)
        self.assertEqual(r6.verifier_status, "INDETERMINATE")
        self.assertTrue(r6.raw_output_preview)
        self.assertIn("foo", r6.raw_output_preview or "")

    def test_clinical_context_summary_injected_into_vlm_messages(self) -> None:
        from pipeline.vlm.medgemma2_vlm import build_medgemma2_multimodal_messages

        msgs = build_medgemma2_multimodal_messages(
            slice_images_and_labels=[],
            prompt_text="Verify candidate.",
            anatomical_context={
                "detected_contrast_phase": "portal_venous",
                "clinical_context_summary": "Oncology history: breast carcinoma | eGFR=38 mL/min",
            },
        )
        txt = msgs[0]["content"][-1]["text"]
        self.assertIn("Structured Clinical Context:", txt)
        self.assertIn("breast carcinoma", txt)


class TestAtlasMergeBreastsAndMLDecoder(unittest.TestCase):
    def test_merge_canonical_organ_atlases_preserves_monai_and_adds_breasts_without_overwrite(self) -> None:
        from pipeline.stage1_anatomy import merge_canonical_organ_atlases
        from pipeline.detectors.hu_candidate_adapter import DeterministicHUCandidateDetector

        nx, ny, nz = 12, 12, 8
        monai = [[[0 for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]
        breasts = [[[0 for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]
        vol_hu = [[[-700.0 for _ in range(nz)] for _ in range(ny)] for _ in range(nx)]

        # Liver (1), right lung (11), left lung (12)
        for x in range(1, 5):
            for y in range(1, 5):
                for z in range(1, 5):
                    monai[x][y][z] = 1
                    vol_hu[x][y][z] = 85.0
        for x in range(6, 10):
            for y in range(1, 4):
                for z in range(2, 6):
                    monai[x][y][z] = 11
                    vol_hu[x][y][z] = -800.0

        # Deliberately overlap breast_right (20) onto lung_right (11) AND background
        for x in range(6, 11):
            for y in range(2, 7):
                for z in range(2, 7):
                    breasts[x][y][z] = 20
                    if monai[x][y][z] == 0:
                        vol_hu[x][y][z] = -90.0  # adipose breast parenchyma

        # Embed a focal soft-tissue mass (>= 15 HU, 3x3x4 = 36 vox = 0.288 cc >= 0.25 cc) inside background-only breast_right
        for x in range(7, 10):
            for y in range(4, 7):
                for z in range(3, 7):
                    vol_hu[x][y][z] = 48.0

        merged = merge_canonical_organ_atlases(
            primary_atlas=None,
            fallback_atlas=monai,
            breast_atlas=breasts,
            target_shape=(nx, ny, nz),
        )
        # Lung right ID 11 must NEVER be overwritten by breast ID 20
        self.assertEqual(merged[7][2][3], 11)
        # Liver ID 1 preserved
        self.assertEqual(merged[2][2][2], 1)
        # Background breast voxels become ID 20
        self.assertEqual(merged[8][5][4], 20)

        det = DeterministicHUCandidateDetector()
        out = det.detect(
            native_ref=None,
            organ_label_map_coarse=merged,
            context={
                "module": "cap",
                "organ_panel": {"organs": {"liver": {}, "lung_right": {}, "breast_right": {}}},
                "volume_hu_coarse": vol_hu,
                "coarse_spacing_mm": (2.0, 2.0, 2.0),
            },
        )
        breast_cands = [c for c in out.candidates if c.source_detector == "det_hu_breast_mass"]
        self.assertGreaterEqual(len(breast_cands), 1)
        self.assertEqual(breast_cands[0].region, "thorax_breast_axilla")

    def test_ml_decoder_32_features_null_refusal_checkpoint_validation_and_op_filtering(self) -> None:
        from pipeline.calibration import CalibrationAdapter, fit_calibration_artifact
        from pipeline.detectors.coarse_global_ml_decoder import (
            CoarseGlobalMultiLabelDetector,
            _unwrap_and_validate_ml_decoder_checkpoint,
            extract_pooled_coarse_features,
        )

        # Exact 32-element feature parity on pure-Python 3D volume + atlas
        vol = [[[40.0 if (x + y) % 2 == 0 else -750.0 for z in range(8)] for y in range(4)] for x in range(4)]
        atlas = [[[1 if z < 4 else 11 for z in range(8)] for y in range(4)] for x in range(4)]
        feats = extract_pooled_coarse_features(vol, atlas)
        self.assertEqual(len(feats), 32)
        self.assertTrue(any(f != 0.0 for f in feats))

        # Corrupt/mismatched checkpoint rejected strictly
        with self.assertRaises(ValueError):
            _unwrap_and_validate_ml_decoder_checkpoint({"unexpected_key": 123})
        state_ok, arch_ok = _unwrap_and_validate_ml_decoder_checkpoint(
            {"state_dict": {"query_embed.weight": 1, "class_proj.weight": 2}, "arch_config": {"decoder_dim": 64}}
        )
        self.assertIn("query_embed.weight", state_ok)
        self.assertEqual(arch_ok["decoder_dim"], 64)

        # Refuse None volume & None pooled_features instead of running on zeros
        det_null = CoarseGlobalMultiLabelDetector(infer_fn=lambda _f: {"ascites": 0.99})
        out_null = det_null.detect(native_ref=None, organ_label_map_coarse=None, context={})
        self.assertEqual(out_null.status, "UNABLE_TO_ASSESS")
        self.assertEqual(out_null.unable_flags[0].reason_code, "LOW_SLICE_RESOLUTION")
        self.assertEqual(len(out_null.candidates), 0)

        # Operating point filtering using calibrated artifact
        cal_records = []
        for i in range(20):
            cal_records.append({"detector_name": "coarse_global_ml_decoder", "finding_category": "ascites", "raw_score": 0.55 + (i % 5) * 0.08, "label": 1})
            cal_records.append({"detector_name": "coarse_global_ml_decoder", "finding_category": "ascites", "raw_score": 0.15 + (i % 5) * 0.08, "label": 0})
        art = fit_calibration_artifact(cal_records, min_positives=15)
        cal_hi_sens = CalibrationAdapter.from_dict(art, operating_point="high_sensitivity_screening")
        cal_hi_spec = CalibrationAdapter.from_dict(art, operating_point="high_specificity_triage")
        det_hi_sens = CoarseGlobalMultiLabelDetector(calibration_adapter=cal_hi_sens, operating_point="high_sensitivity_screening", infer_fn=lambda _f: {"ascites": 0.50})
        det_hi_spec = CoarseGlobalMultiLabelDetector(calibration_adapter=cal_hi_spec, operating_point="high_specificity_triage", infer_fn=lambda _f: {"ascites": 0.50})
        c_sens = det_hi_sens.detect(None, None, context={"pooled_coarse_features": feats})
        c_spec = det_hi_spec.detect(None, None, context={"pooled_coarse_features": feats})
        self.assertGreaterEqual(len(c_sens.candidates), len(c_spec.candidates))


class TestEndToEndGlueIntegration(unittest.TestCase):
    def test_full_unmocked_post_seg_to_html_glue_and_empty_optional_safety(self) -> None:
        from PIL import Image
        from pipeline.attribute_embedder import finding_dict_to_attribute_record
        from pipeline.clinical_context import ingest_clinical_context
        from pipeline.detectors.hu_candidate_adapter import (
            DeterministicHUCandidateDetector,
            deduplicate_canonical_findings,
        )
        from pipeline.evidence_gate import build_evidence_registry, enforce_evidence_gate
        from pipeline.input_gate import reconcile_contrast_phase_unable_flags
        from pipeline.longitudinal_compare import compare_longitudinal_report_only
        from pipeline.numeric_guard import enforce_numeric_guard
        from pipeline.report_drafter import validate_structured_report_dict
        from pipeline.report_exporter import (
            build_draft_report_html,
            generate_finding_visual_gallery,
            reconcile_gallery_finding_ids,
        )
        from pipeline.schemas import FindingAttributeRecord, UnableToAssessFlag
        from pipeline.vlm.medgemma2_vlm import MedGemma2VLM

        # Synthetic 3D portal-venous volume + organ panel
        vol_hu = [[[82.0 for _ in range(10)] for _ in range(10)] for _ in range(10)]
        organ_panel = {
            "detected_contrast_phase": "portal_venous",
            "organs": {
                "liver": {"volume_cc": 1450.0, "max_3d_diameter_mm": 205.0, "mean_hu": 84.0, "bbox": [1, 8, 1, 8, 1, 8]},
            },
            "hepatic_mass_findings": [
                {
                    "finding_name": "focal hepatic mass",
                    "subregion": "right hepatic lobe",
                    "slice_index": 5,
                    "max_3d_diameter_mm": 24.0,
                    "volume_cc": 6.5,
                    "mean_hu": 42.0,
                    "hu_delta": -42.0,
                    "detail": "Right hepatic lobe hypodense mass 24.0 mm (6.5 cc, 42.0 HU).",
                }
            ],
            "chest_screen_flags": [
                {
                    "organ": "lung_right",
                    "flag_type": "PULMONARY_OPACITY",
                    "slice_index": 7,
                    "volume_cc": 0.8,
                    "detail": "Subtle pulmonary vessel branch mimicker.",
                }
            ],
        }

        # 1. Deterministic HU candidates + stale CONTRAST_PHASE_INCOMPATIBLE flag
        det_out = DeterministicHUCandidateDetector().detect(
            native_ref=None,
            organ_label_map_coarse=None,
            context={"module": "cap", "organ_panel": organ_panel, "volume_hu_coarse": vol_hu},
        )
        stale_flags = [
            UnableToAssessFlag(
                region="abdomen",
                reason_code="CONTRAST_PHASE_INCOMPATIBLE",
                detail="Header lacked contrast tag.",
            ).to_dict()
        ]
        reconciled_uta = reconcile_contrast_phase_unable_flags(
            list(u.to_dict() for u in det_out.unable_flags) + stale_flags,
            "portal_venous",
        )
        self.assertFalse(any(u.get("reason_code") == "CONTRAST_PHASE_INCOMPATIBLE" for u in reconciled_uta))

        # 2. Regional VLM verifier with messy thinking-tagged outputs
        hep_cand = next(c for c in det_out.candidates if "hepatic" in c.finding_type)
        art_cand = next(c for c in det_out.candidates if "pulmonary" in c.finding_type)
        dummy_img = Image.new("RGB", (64, 64), (100, 100, 100))
        reg_pkgs = {
            "abdomen": {
                "selected_candidates": [hep_cand],
                "deferred_candidates": [],
                "candidate_slabs": {hep_cand.finding_id: {"rgb_pil_pairs": [(dummy_img, "Z=5")], "slice_indices": [5]}},
                "regional_context": {},
            },
            "thorax_breast_axilla": {
                "selected_candidates": [art_cand],
                "deferred_candidates": [],
                "candidate_slabs": {art_cand.finding_id: {"rgb_pil_pairs": [(dummy_img, "Z=7")], "slice_indices": [7]}},
                "regional_context": {},
            },
        }

        def _messy_gen(_pairs: Any, prompt: str, _ctx: Any) -> str:
            if hep_cand.finding_id in prompt:
                return (
                    '<unused94>\nthought\n{"verifier_status": "LIKELY_ARTIFACT"} decoy<unused95>'
                    '```json\n{"verifier_status": "VERIFIED_FINDING", "confidence": 0.94, '
                    '"clinical_description": "Hypodense right hepatic lobe mass verified.",}\n```'
                )
            return "{'verifier_status': 'LIKELY_ARTIFACT', 'artifact_subtype': 'pulmonary_vessel', 'confidence': 0.88, 'clinical_description': 'Normal vessel.'}"

        mg2 = MedGemma2VLM(profile="colab_t4", mode="cap")
        ver_res = mg2.run_regional_verification_passes(reg_pkgs, generate_fn=_messy_gen)
        ver_by_id = ver_res["verifications_by_id"]
        self.assertEqual(ver_by_id[hep_cand.finding_id]["verifier_status"], "VERIFIED_FINDING")
        self.assertEqual(ver_by_id[art_cand.finding_id]["verifier_status"], "LIKELY_ARTIFACT")

        # 3. Deduplicate + gallery anchor reconciliation
        stage4_mock = {
            "classified_findings": [
                {
                    "finding_id": "pf_01",
                    "finding_name": "focal hepatic mass",
                    "lesion_category": "focal_hepatic_mass_or_lesion",
                    "subregion_location": "right hepatic lobe",
                    "slice_index": 5,
                    "largest_diameter_mm": 24.0,
                    "total_volume_cc": 6.5,
                    "mean_hu": 42.0,
                }
            ]
        }
        dedup = deduplicate_canonical_findings(
            candidates=list(det_out.candidates),
            stage4_findings=stage4_mock["classified_findings"],
            verifications_by_id=ver_by_id,
        )
        canonical_findings = dedup["canonical_findings"]

        with tempfile.TemporaryDirectory() as td:
            prior_txt = Path(td) / "prior_report.txt"
            prior_txt.write_text(
                "2026-06-01: Right hepatic lobe mass measuring 15.0 mm, without biliary dilation. "
                "Left lung 8.0 mm nodule, no right pleural effusion. "
                "Left renal simple cyst 12.0 mm.",
                encoding="utf-8",
            )
            clin_ctx = ingest_clinical_context(
                indication="Follow-up oncology CAP CT",
                prior_report_path=prior_txt,
            )
            prior_recs = [FindingAttributeRecord.from_dict(r) for r in clin_ctx["prior_report_findings"]]
            self.assertEqual(len(prior_recs), 3)
            # Confirm negated right pleural effusion did NOT pollute left lung nodule laterality
            lung_pri = next(r for r in prior_recs if r.organ == "lung")
            self.assertEqual(lung_pri.laterality, "left")

            cur_recs = [
                finding_dict_to_attribute_record(f, source="current_3d", study_date="2027-01-01")
                for f in canonical_findings
                if f.get("verifier_status") != "LIKELY_ARTIFACT"
            ]
            long_res = compare_longitudinal_report_only(cur_recs, prior_recs)
            statuses = {d["organ"]: d["status"] for d in long_res["deltas"]}
            self.assertEqual(statuses.get("liver"), "ENLARGING")
            self.assertEqual(statuses.get("lung"), "RESOLVED")

            hep_delta = next(d for d in long_res["deltas"] if d["organ"] == "liver")
            self.assertEqual(hep_delta["diameter_delta_pct"], 60.0)

            gallery, _ = generate_finding_visual_gallery(
                volume_hu=vol_hu,
                output_dir=td,
                stage4_classifications=stage4_mock,
                organ_panel=organ_panel,
            )
            gallery = reconcile_gallery_finding_ids(gallery, canonical_findings, dedup["id_alias_map"])
            self.assertEqual(gallery[0]["finding_id"], hep_cand.finding_id)

            # 4. Evidence Gate -> External Numeric Guard -> HTML Export
            reg = build_evidence_registry(
                series_uid="SER1",
                v4_candidates=list(det_out.candidates),
                v4_verifications=ver_res,
                pathology_findings=canonical_findings,
                stage4_classifications=stage4_mock,
                organ_panel=organ_panel,
                longitudinal_comparison=long_res,
            )
            raw_rep = validate_structured_report_dict({
                "technique": "3D CT CAP portal venous.",
                "clinical_indication": "Oncology follow-up.",
                "findings": (
                    f"[#{hep_cand.finding_id}] Right hepatic lobe mass measures 24.0 mm (6.5 cc, 42.0 HU), "
                    "enlarging +60.0% from prior 15.0 mm. "
                    "Prior left lung 8.0 mm nodule has resolved. "
                    f"[#{art_cand.finding_id}] Right lung opacity suspicious for nodule."
                ),
                "impression": [f"[#{hep_cand.finding_id}] Enlarging right hepatic lobe mass (24.0 mm, +60.0%)."],
                "pathology_findings": canonical_findings,
                "uncertainty_and_limitations": "AI draft for radiologist sign-off.",
                "unable_to_assess": reconciled_uta,
                "clinical_context": clin_ctx,
                "longitudinal_comparison": long_res,
            }).to_dict()

            gated_rep, ev_res = enforce_evidence_gate(raw_rep, reg, strict_mode=False)
            # Artifact candidate quarantined, RESOLVED prior lung nodule kept!
            self.assertTrue(any("LIKELY_ARTIFACT" in r for r in ev_res.violation_reasons))
            self.assertIn("resolved", gated_rep["findings"].lower())
            self.assertFalse(any(p.get("finding_id") == art_cand.finding_id for p in gated_rep["pathology_findings"]))

            structured_metrics = {
                "primary_organ": {"volume_cc": 1450.0, "max_diameter_mm": 205.0},
                "pathology_findings": gated_rep["pathology_findings"],
                "longitudinal_deltas": long_res["deltas"],
                "hepatic_mass_findings": organ_panel["hepatic_mass_findings"],
            }
            guarded_rep, ng_res = enforce_numeric_guard(
                gated_rep,
                structured_metrics,
                module="cap",
            )
            self.assertTrue(ng_res["numeric_guard_passed"], msg=str(ng_res))
            self.assertEqual(ng_res["enforcement_action"], "PASSED_ORIGINAL")

            html_full = build_draft_report_html(
                report=guarded_rep,
                measurements_payload={"study_metadata": {"modality": "CT", "detected_contrast_phase": "portal_venous"}},
                consensus={"unable_to_assess": reconciled_uta},
                audit_log={"numeric_guard": ng_res, "numeric_guard_status": "PASSED"},
                organ_panel=organ_panel,
                pathology_findings=guarded_rep["pathology_findings"],
                stage4_classifications=stage4_mock,
                finding_gallery=gallery,
            )
            # 1-to-1 anchor match between inline evidence badge & gallery card
            expected_anchor = f"finding-card-{hep_cand.finding_id}"
            self.assertIn(f"id='{expected_anchor}'", html_full)
            self.assertIn(f"href='#{expected_anchor}'", html_full)
            # Quarantined artifact excluded from primary pathology table
            self.assertIn("Quarantined Unverified VLM Notes", html_full)
            # Maximally populated HTML also renders Clinical Context & Longitudinal Comparison
            self.assertIn("Longitudinal Comparison (Prior vs. Current)", html_full)

            # Minimal / empty / None-nullable safety check
            html_min = build_draft_report_html(
                report={"findings": "Normal.", "impression": ["1. No acute finding."]},
                measurements_payload={"study_metadata": None, "measurement": {"volume_cc": None, "max_diameter_mm": None}},
                consensus=None,
                audit_log=None,
            )
            self.assertIn("Normal.", html_min)

    def test_zero_heavy_wave2_imports_on_standard_pipeline(self) -> None:
        code = (
            "import sys\n"
            f"sys.path.insert(0, r'{PROJECT_ROOT}')\n"
            "import pipeline.run_end_to_end\n"
            "for mod in ('unigradicon', 'sentence_transformers', 'peft', 'torchaudio', 'voxtell'):\n"
            "    assert mod not in sys.modules, f'Unexpected import: {mod}'\n"
            "print('WAVE2_IMPORTS_CLEAN')\n"
        )
        proc = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, check=True)
        self.assertIn("WAVE2_IMPORTS_CLEAN", proc.stdout)


if __name__ == "__main__":
    unittest.main()
