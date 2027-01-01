"""
Offline Pure-Python CPU Unit Tests for OmniRad SI v4.1 Sprint 5 (`tests/test_v40_sprint5.py`).

Validates:
  1. Clinical context ingestion: FHIR R4 bundle + lab text extraction + PII scrubbing +
     `renal_risk_flag` + `breast_oncology_detected` + `< 0.2 s` overhead
  2. Hard Symbolic Compatibility Gate strictly blocking opposing `laterality` (`left` vs `right`)
     and incompatible `organ` compartments (`liver` vs `lung`) before vector similarity
  3. Mode 2 `PRIOR_REPORT_ATTRIBUTE_ONLY` matching, RECIST 1.1 status math (`ENLARGING`, `STABLE`,
     `NEW`, `RESOLVED`), and non-volumetric disclosure
  4. Mode 1 `DICOM_DEFORMABLE_PLUS_ATTRIBUTE`: synthetic warped-IoU + attribute fusion + VDT,
     missing-`uniGradICON` fail-safe `UNABLE_TO_COMPARE`, and opt-in `--allow-affine-fallback`
  5. External `enforce_numeric_guard()` validating signed longitudinal RECIST deltas (`+12.0 mm`,
     `+40.0%`) and HTML export rendering both Clinical Context & Longitudinal Comparison sections
  6. Zero-overhead lazy-import invariant (`unigradicon`, `sentence_transformers`, `pypdf`,
     `pdfplumber` absent from `sys.modules` on standard runs)
"""

from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pipeline.attribute_embedder import (
    AttributeAwareFindingEmbedder,
    check_symbolic_compatibility,
)
from pipeline.clinical_context import (
    ingest_clinical_context,
    parse_prior_report_findings,
    scrub_pii_text,
)
from pipeline.longitudinal_compare import (
    compare_longitudinal_dicom,
    compare_longitudinal_report_only,
)
from pipeline.numeric_guard import enforce_numeric_guard
from pipeline.report_exporter import build_draft_report_html
from pipeline.schemas import FindingAttributeRecord


class TestV41Sprint5ContextAndLongitudinal(unittest.TestCase):
    def test_clinical_context_fhir_labs_pii_scrubbing_and_breast_trigger(self) -> None:
        fhir_bundle = {
            "resourceType": "Bundle",
            "entry": [
                {
                    "resource": {
                        "resourceType": "Patient",
                        "name": [{"text": "Ayesha Khan"}],
                        "identifier": [{"value": "MRN-998877"}],
                        "telecom": [{"value": "+92-300-1234567"}],
                        "birthDate": "1974-05-12",
                    }
                },
                {
                    "resource": {
                        "resourceType": "Condition",
                        "code": {"text": "Invasive ductal carcinoma of left breast"},
                    }
                },
                {
                    "resource": {
                        "resourceType": "Procedure",
                        "code": {"text": "Left breast lumpectomy"},
                        "performedDateTime": "2025-04-10T09:00:00Z",
                    }
                },
                {
                    "resource": {
                        "resourceType": "Observation",
                        "code": {"text": "eGFR"},
                        "valueQuantity": {"value": 36, "unit": "mL/min"},
                    }
                },
            ],
        }
        with tempfile.TemporaryDirectory() as tmp:
            fhir_p = Path(tmp) / "fhir.json"
            lab_p = Path(tmp) / "labs.txt"
            fhir_p.write_text(json.dumps(fhir_bundle), encoding="utf-8")
            lab_p.write_text(
                "Patient Name: Ayesha Khan\nMRN: 998877\nCNIC: 35202-1234567-1\nPhone: 0300-1234567\n"
                "Serum Creatinine: 1.9 mg/dL\nCA 15-3: 48.2 U/mL\nCEA: 6.1 ng/mL\n",
                encoding="utf-8",
            )
            t0 = time.perf_counter()
            ctx = ingest_clinical_context(
                indication="Follow-up oncology staging. MRN: 998877",
                fhir_json_path=fhir_p,
                lab_pdf_path=lab_p,
            )
            elapsed = time.perf_counter() - t0
            self.assertLess(elapsed, 0.2)
            self.assertTrue(ctx["renal_risk_flag"])
            self.assertTrue(ctx["breast_oncology_detected"])
            self.assertEqual(ctx["labs"]["creatinine"]["value"], 1.9)
            self.assertEqual(ctx["labs"]["egfr"]["value"], 36.0)
            self.assertEqual(ctx["labs"]["ca_15_3"]["value"], 48.2)
            self.assertEqual(ctx["prior_surgeries"][0]["laterality"], "left")
            self.assertEqual(ctx["prior_surgeries"][0]["date"], "2025-04-10")

            dumped = json.dumps(ctx)
            for pii in ("Ayesha Khan", "998877", "35202-1234567-1", "1234567"):
                self.assertNotIn(pii, dumped)

    def test_hard_symbolic_gate_blocks_opposing_laterality_and_organ_mismatch(self) -> None:
        emb = AttributeAwareFindingEmbedder()
        left_nod = FindingAttributeRecord(
            finding_id="cur_l",
            organ="lung",
            subregion_lobe="upper lobe",
            laterality="left",
            finding_category="nodule",
            morphology_attenuation="solid",
            max_diameter_mm=9.0,
        )
        right_nod = FindingAttributeRecord(
            finding_id="pri_r",
            organ="lung",
            subregion_lobe="upper lobe",
            laterality="right",
            finding_category="nodule",
            morphology_attenuation="solid",
            max_diameter_mm=9.0,
        )
        liver_mass = FindingAttributeRecord(
            finding_id="pri_liv",
            organ="liver",
            subregion_lobe="right lobe",
            laterality="right",
            finding_category="nodule",
            morphology_attenuation="solid",
            max_diameter_mm=9.0,
        )
        ok_lat, reason_lat = check_symbolic_compatibility(left_nod, right_nod)
        self.assertFalse(ok_lat)
        self.assertEqual(reason_lat, "opposing_laterality_left_vs_right")
        sim_lat = emb.compute_similarity(left_nod, right_nod)
        self.assertFalse(sim_lat["compatible"])
        self.assertEqual(sim_lat["similarity"], 0.0)

        sim_org = emb.compute_similarity(right_nod, liver_mass)
        self.assertFalse(sim_org["compatible"])
        self.assertEqual(sim_org["similarity"], 0.0)

    def test_prior_report_attribute_only_matching_and_recist_math(self) -> None:
        prior_txt = (
            "Study Date: 2026-07-01.\n"
            "Right hepatic lobe hypodense mass measuring 30 mm.\n"
            "Left renal cortical cyst measuring 10 mm.\n"
            "No pleural effusion.\n"
        )
        p_date, prior_recs = parse_prior_report_findings(prior_txt)
        self.assertEqual(p_date, "2026-07-01")
        self.assertEqual(len(prior_recs), 2)

        cur_recs = [
            FindingAttributeRecord(
                finding_id="cur_hep",
                organ="liver",
                subregion_lobe="right hepatic lobe",
                laterality="right",
                finding_category="mass",
                max_diameter_mm=42.0,
                study_date="2026-12-28",
            ),
            FindingAttributeRecord(
                finding_id="cur_cyst",
                organ="kidney",
                subregion_lobe="left lower pole",
                laterality="left",
                finding_category="cyst",
                max_diameter_mm=10.0,
                study_date="2026-12-28",
            ),
            FindingAttributeRecord(
                finding_id="cur_lung_new",
                organ="lung",
                subregion_lobe="right upper lobe",
                laterality="right",
                finding_category="nodule",
                max_diameter_mm=8.0,
                study_date="2026-12-28",
            ),
        ]
        res = compare_longitudinal_report_only(cur_recs, prior_recs)
        self.assertEqual(res["mode"], "PRIOR_REPORT_ATTRIBUTE_ONLY")
        self.assertEqual(res["registration_method"], "attribute_report_only")
        self.assertFalse(res["deformable_registration_used"])
        self.assertIn("verify slice-by-slice", res["disclosure"].lower())

        by_cur = {d["current_finding_id"]: d for d in res["deltas"]}
        self.assertEqual(by_cur["cur_hep"]["status"], "ENLARGING")
        self.assertEqual(by_cur["cur_hep"]["diameter_delta_mm"], 12.0)
        self.assertEqual(by_cur["cur_hep"]["diameter_delta_pct"], 40.0)
        self.assertEqual(by_cur["cur_cyst"]["status"], "STABLE")
        self.assertEqual(by_cur["cur_lung_new"]["status"], "NEW")

    def test_dicom_deformable_fusion_failsafe_and_affine_fallback(self) -> None:
        cur_m = [[[1 if (x < 2 and y < 2) else 0 for _ in range(2)] for y in range(4)] for x in range(4)]
        pri_m = [[[1 if (x < 2 and y < 2) else 0 for _ in range(2)] for y in range(4)] for x in range(4)]
        cur_rec = [
            FindingAttributeRecord(
                finding_id="c1",
                organ="liver",
                laterality="right",
                finding_category="mass",
                max_diameter_mm=40.0,
                volume_cc=20.0,
                study_date="2026-12-28",
            )
        ]
        pri_rec = [
            FindingAttributeRecord(
                finding_id="p1",
                organ="liver",
                laterality="right",
                finding_category="mass",
                max_diameter_mm=28.0,
                volume_cc=10.0,
                study_date="2026-07-01",
            )
        ]

        # 1. Fail-safe default when uniGradICON is unavailable
        fail_res = compare_longitudinal_dicom(cur_rec, pri_rec, allow_affine_fallback=False)
        self.assertEqual(fail_res["status"], "UNABLE_TO_COMPARE")
        self.assertFalse(fail_res["deformable_registration_used"])
        self.assertEqual(fail_res["unable_to_assess"][0]["reason_code"], "MODEL_WEIGHTS_UNAVAILABLE")

        # 2. Opt-in SimpleITK affine fallback carries explicit manual-verification warning
        aff_res = compare_longitudinal_dicom(
            cur_rec,
            pri_rec,
            current_masks={"c1": cur_m},
            prior_masks={"p1": pri_m},
            allow_affine_fallback=True,
            affine_register_fn=lambda payload: {"warped_prior_masks": payload["prior_masks"]},
        )
        self.assertEqual(aff_res["status"], "COMPLETED")
        self.assertEqual(aff_res["registration_method"], "simpleitk_affine_fallback")
        self.assertFalse(aff_res["deformable_registration_used"])
        self.assertTrue(any("manually verify" in w.lower() for w in aff_res["warnings"]))

        # 3. Injectable uniGradICON deformable registration + VDT computation (180d, 10cc -> 20cc => VDT=180.0d)
        bucket = []
        def_res = compare_longitudinal_dicom(
            cur_rec,
            pri_rec,
            current_masks={"c1": cur_m},
            prior_masks={"p1": pri_m},
            deformable_register_fn=lambda payload: {"warped_prior_masks": payload["prior_masks"]},
            audit_bucket=bucket,
        )
        self.assertEqual(def_res["registration_method"], "unigradicon_deformable")
        self.assertTrue(def_res["deformable_registration_used"])
        self.assertEqual(def_res["deltas"][0]["status"], "ENLARGING")
        self.assertEqual(def_res["deltas"][0]["warped_iou"], 1.0)
        self.assertEqual(def_res["deltas"][0]["interval_days"], 180)
        self.assertEqual(def_res["deltas"][0]["volume_doubling_time_days"], 180.0)
        self.assertEqual(bucket[0]["stage"], "prior_unigradicon_registration")

    def test_external_numeric_guard_validates_longitudinal_deltas_and_html_export(self) -> None:
        long_data = {
            "mode": "PRIOR_REPORT_ATTRIBUTE_ONLY",
            "status": "COMPLETED",
            "registration_method": "attribute_report_only",
            "deformable_registration_used": False,
            "disclosure": "Matched against prior report text only; verify slice-by-slice on prior PACS images.",
            "deltas": [
                {
                    "current_finding_id": "cur_hep",
                    "prior_finding_id": "prior_01",
                    "organ": "liver",
                    "laterality": "right",
                    "finding_category": "mass",
                    "status": "ENLARGING",
                    "current_diameter_mm": 42.0,
                    "prior_diameter_mm": 30.0,
                    "diameter_delta_mm": 12.0,
                    "diameter_delta_pct": 40.0,
                }
            ],
        }
        rep_ok = {
            "findings": "Right hepatic lobe mass enlarged by +12.0 mm (+40.0%) compared with prior.",
            "impression": ["1. Enlarging right hepatic mass (+12.0 mm, +40.0%)."],
            "clinical_context": {
                "oncology_history": ["Invasive ductal carcinoma of left breast"],
                "prior_surgeries": [{"procedure": "Left lumpectomy", "date": "2025-04-10"}],
                "labs": {"egfr": {"value": 36.0, "unit": "mL/min"}},
                "renal_risk_flag": True,
            },
            "longitudinal_comparison": long_data,
        }
        _, ng_ok = enforce_numeric_guard(
            rep_ok,
            structured_metrics={"longitudinal_deltas": long_data["deltas"]},
            module="abdomen",
        )
        self.assertTrue(ng_ok["numeric_guard_passed"])

        rep_bad = {
            "findings": "Right hepatic lobe mass enlarged by +85.0% compared with prior.",
            "impression": ["1. Enlarging hepatic mass (+85.0%)."],
        }
        _, ng_bad = enforce_numeric_guard(
            rep_bad,
            structured_metrics={"longitudinal_deltas": long_data["deltas"], "primary_organ": {"prompt": "liver", "volume_cc": 1450.0, "max_diameter_mm": 205.0}},
            module="abdomen",
        )
        self.assertFalse(ng_bad["numeric_guard_passed"])

        html_out = build_draft_report_html(
            report={
                **rep_ok,
                "technique": "3D CAP CT",
                "clinical_indication": "Oncology follow-up",
                "uncertainty_and_limitations": "Draft awaiting sign-off.",
            },
            measurements_payload={"study_metadata": {"modality": "CT"}},
            consensus=None,
            audit_log={"numeric_guard_status": "PASSED"},
        )
        self.assertIn("Clinical Context", html_out)
        self.assertIn("RENAL RISK ALERT", html_out)
        self.assertIn("Longitudinal Comparison (Prior vs. Current)", html_out)
        self.assertIn("ENLARGING", html_out)
        self.assertIn("+12.0 mm", html_out)
        self.assertIn("attribute_report_only", html_out)

    def test_zero_overhead_lazy_imports(self) -> None:
        _ = ingest_clinical_context(indication="Routine CT review")
        _ = scrub_pii_text("Patient Name: Test User")
        _ = AttributeAwareFindingEmbedder().encode(
            FindingAttributeRecord(finding_id="f1", organ="liver", laterality="right", finding_category="mass")
        )
        for heavy_mod in ("unigradicon", "sentence_transformers", "pypdf", "pdfplumber"):
            self.assertNotIn(heavy_mod, sys.modules)


if __name__ == "__main__":
    unittest.main()
