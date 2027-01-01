"""
Offline CPU Unit Tests for OmniRad SI v4.1 — Sprint 6 (`tests/test_v40_sprint6.py`).

Verifies:
  1. Read-only tool-calling clinical orchestrator:
       - `26b_moe` hard-blocked on `colab_t4` (`ValueError`) vs allowed on `hospital_24gb`
       - non-allowlisted tools rejected (`ValueError` + logged in `rejected_calls`)
       - `max_tool_calls` cap enforced
       - anti-co-residency barrier (`unload_orchestrator -> run_tool (loaded=False) -> reclaim_memory -> reload`)
       - auditable `v4_orchestrator_trace.json` persistence
       - `enforce_numeric_guard()` strictly external (not imported/called in `pipeline/orchestrator.py`)
  2. MedASR dictation adapter:
       - zero lazy import on standard `pipeline.run_end_to_end` import
       - missing weights emits `UnableToAssessFlag(reason_code="MODEL_WEIGHTS_UNAVAILABLE")`
       - numeric mismatch advisories emitted without mutating `structured_metrics`
       - HTML report renders **Radiologist Dictation Addendum** cleanly
  3. `scripts/evaluate_medasr_wer.py` exact WER / CER / Critical Clinical Token Error Rate + `--dry-run`
  4. `scripts/benchmark_quant_parity.py` PASS/FAIL gates + `--dry-run` JSON/Markdown outputs
  5. `run_end_to_end.py` CLI flag parsing (`--orchestrator`, `--orchestrator-model`, `--dictation-audio`)
"""

from __future__ import annotations

import copy
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))


class TestSprint6Orchestrator(unittest.TestCase):
    def test_resolve_orchestrator_model_blocks_26b_on_colab_t4(self) -> None:
        from pipeline.orchestrator import resolve_orchestrator_model

        with self.assertRaises(ValueError) as ctx:
            resolve_orchestrator_model(profile="colab_t4", orchestrator_model="26b_moe")
        self.assertIn("hard-blocked", str(ctx.exception).lower())

        t4_e4b = resolve_orchestrator_model(profile="colab_t4", orchestrator_model="e4b")
        self.assertEqual(t4_e4b["profile"], "colab_t4")
        self.assertEqual(t4_e4b["model_key"], "e4b")
        self.assertTrue(t4_e4b["load_in_4bit"])

        hosp_26b = resolve_orchestrator_model(
            profile="hospital_24gb",
            orchestrator_model="26b_moe",
            custom_26b_model_id="org/custom-medgemma-moe",
        )
        self.assertEqual(hosp_26b["profile"], "hospital_24gb")
        self.assertEqual(hosp_26b["model_id"], "org/custom-medgemma-moe")
        self.assertTrue(hosp_26b["requires_80gb_or_4bit_hospital"])

    def test_orchestrator_allowlist_cap_and_anti_coresidency_barrier(self) -> None:
        from pipeline.orchestrator import ClinicalToolOrchestrator

        events = []

        def _load() -> None:
            events.append("loaded")

        def _unload() -> None:
            events.append("unloaded")

        orch_box = {}

        def _heavy_seg(region: str = "abdomen") -> dict:
            # Strict invariant: orchestrator must be unloaded during heavy 3D vision tools
            self.assertFalse(orch_box["orch"].is_loaded)
            events.append(f"heavy_seg:{region}")
            return {"status": "ok", "region": region}

        def _ctx_query() -> dict:
            events.append("ctx_query")
            return {"oncology_history": ["breast carcinoma"]}

        orch = ClinicalToolOrchestrator(
            profile="colab_t4",
            orchestrator_model="e4b",
            max_tool_calls=2,
            tool_handlers={
                "run_organ_segmentation": _heavy_seg,
                "query_clinical_context": _ctx_query,
            },
            load_orchestrator_fn=_load,
            unload_orchestrator_fn=_unload,
        )
        orch_box["orch"] = orch

        with self.assertRaises(ValueError):
            orch.invoke_tool("delete_patient_record")
        self.assertEqual(len(orch.rejected_calls), 1)

        with tempfile.TemporaryDirectory() as td:
            trace_path = Path(td) / "v4_orchestrator_trace.json"
            trace = orch.execute_plan(
                plan=[
                    {"tool_name": "run_organ_segmentation", "args": {"region": "abdomen"}},
                    {"tool_name": "query_clinical_context", "args": {}},
                    {"tool_name": "query_clinical_context", "args": {}},  # exceeds cap=2
                ],
                trace_output_path=trace_path,
            )
            self.assertTrue(trace_path.is_file())
            saved = json.loads(trace_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["total_tool_calls"], 2)
            self.assertEqual(len(saved["capped_calls"]), 1)
            self.assertTrue(saved["external_numeric_guard_required"])
            self.assertFalse(orch.is_loaded)

            ev_names = [e["event"] for e in trace["lifecycle_events"]]
            idx_unload = ev_names.index("unload_orchestrator")
            idx_run = ev_names.index("run_tool:run_organ_segmentation")
            idx_reclaim = ev_names.index("reclaim_memory")
            idx_reload = ev_names.index("reload_orchestrator")
            self.assertLess(idx_unload, idx_run)
            self.assertLess(idx_run, idx_reclaim)
            self.assertLess(idx_reclaim, idx_reload)

    def test_orchestrator_does_not_embed_numeric_guard(self) -> None:
        src = (PROJECT_ROOT / "pipeline" / "orchestrator.py").read_text(encoding="utf-8")
        self.assertNotIn("enforce_numeric_guard", src)


class TestSprint6MedASRAndReport(unittest.TestCase):
    def test_lazy_import_isolation_on_standard_pipeline_import(self) -> None:
        code = (
            "import sys; "
            f"sys.path.insert(0, r'{PROJECT_ROOT}'); "
            "import pipeline.run_end_to_end; "
            "assert 'pipeline.orchestrator' not in sys.modules; "
            "assert 'pipeline.asr.medasr_adapter' not in sys.modules; "
            "assert 'torchaudio' not in sys.modules; "
            "assert 'soundfile' not in sys.modules; "
            "assert 'librosa' not in sys.modules; "
            "print('LAZY_OK')"
        )
        proc = subprocess.run(
            [sys.executable, "-B", "-c", code],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("LAZY_OK", proc.stdout)

    def test_missing_weights_emits_unable_to_assess(self) -> None:
        from pipeline.asr import MedASRDictationAdapter

        with tempfile.TemporaryDirectory() as td:
            fake_wav = Path(td) / "clip.wav"
            fake_wav.write_bytes(b"RIFF")
            adapter = MedASRDictationAdapter(local_dir=Path(td) / "nonexistent_weights")
            res = adapter.transcribe(fake_wav)
            self.assertEqual(res.status, "UNABLE_TO_ASSESS")
            self.assertEqual(len(res.unable_to_assess), 1)
            self.assertEqual(res.unable_to_assess[0]["reason_code"], "MODEL_WEIGHTS_UNAVAILABLE")

    def test_numeric_mismatch_advisory_and_html_addendum_without_mutation(self) -> None:
        from pipeline.asr import MedASRDictationAdapter
        from pipeline.report_drafter import validate_structured_report_dict
        from pipeline.report_exporter import build_draft_report_html

        structured_metrics = {
            "primary_organ": {"max_diameter_mm": 22.4, "volume_cc": 14.2, "mean_hu": 42.0},
            "stage4_classifications": [],
        }
        snapshot = copy.deepcopy(structured_metrics)

        adapter = MedASRDictationAdapter(
            transcribe_fn=lambda _p: "Right hepatic lesion measures 45 mm and 14.2 cc at 42 HU."
        )
        res = adapter.transcribe("dummy.wav", structured_metrics=structured_metrics)
        self.assertEqual(res.status, "COMPLETED")
        self.assertEqual(structured_metrics, snapshot)  # strictly unmutated
        self.assertEqual(len(res.numeric_mismatch_advisories), 1)
        self.assertIn("45 mm", res.numeric_mismatch_advisories[0]["dictated_token"])

        rep = validate_structured_report_dict({
            "technique": "3D CT abdomen portal venous.",
            "clinical_indication": "Evaluate right hepatic lesion.",
            "findings": "Right hepatic lesion measures 22.4 mm (14.2 cc, 42.0 HU).",
            "impression": ["Right hepatic lesion measuring 22.4 mm."],
            "uncertainty_and_limitations": "AI draft requiring radiologist sign-off.",
            "dictation_addendum": res.to_dict(),
        }).to_dict()
        html = build_draft_report_html(
            report=rep,
            measurements_payload={"study_metadata": {"modality": "CT"}},
            consensus=None,
            audit_log=None,
        )
        self.assertIn("Radiologist Dictation Addendum", html)
        self.assertIn("NUMERIC MISMATCH", html)
        self.assertIn("45 mm", html)


class TestSprint6ScriptsAndCLI(unittest.TestCase):
    def test_evaluate_medasr_wer_math_and_dry_run_cli(self) -> None:
        from scripts.evaluate_medasr_wer import (
            compute_cer,
            compute_critical_clinical_token_error_rate,
            compute_wer,
        )

        w_exact = compute_wer("Left renal cyst 12.5 mm.", "Left renal cyst 12.5 mm.")
        self.assertEqual(w_exact["wer"], 0.0)
        self.assertEqual(compute_cer("No effusion", "No effusion")["cer"], 0.0)

        crit_flip = compute_critical_clinical_token_error_rate(
            "Small 6.4 mm left lower lobe pulmonary nodule.",
            "Small 6.4 mm right lower lobe pulmonary nodule.",
        )
        self.assertEqual(crit_flip["substitutions"], 1)
        self.assertGreater(crit_flip["critical_clinical_token_error_rate"], 0.0)

        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "wer.json"
            proc = subprocess.run(
                [sys.executable, "-B", str(PROJECT_ROOT / "scripts" / "evaluate_medasr_wer.py"), "--dry-run", "--output-json", str(out_json)],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("[MEDASR_WER]", proc.stdout)
            data = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(data["sample_count"], 5)
            self.assertIn("corpus_critical_clinical_token_error_rate", data)

    def test_benchmark_quant_parity_pass_fail_and_dry_run_cli(self) -> None:
        from scripts.benchmark_quant_parity import evaluate_quantization_parity

        base = {
            "e4b_bf16": {"sensitivity": 0.92, "false_positive_rate": 0.06, "json_schema_adherence": 1.0, "prefill_latency_sec": 1.0, "decode_latency_sec": 2.0, "peak_vram_mb": 11000.0},
            "e4b_nf4": {"sensitivity": 0.91, "false_positive_rate": 0.07, "json_schema_adherence": 0.99, "prefill_latency_sec": 1.2, "decode_latency_sec": 2.3, "peak_vram_mb": 6500.0},
        }
        self.assertTrue(evaluate_quantization_parity(base)["parity_passed"])

        bad = copy.deepcopy(base)
        bad["e4b_nf4"]["sensitivity"] = 0.85  # drop 0.07 > 0.02
        bad["e4b_nf4"]["json_schema_adherence"] = 0.95  # < 0.98
        res_bad = evaluate_quantization_parity(bad)
        self.assertFalse(res_bad["parity_passed"])
        self.assertEqual(len(res_bad["variants"]["e4b_nf4"]["failure_reasons"]), 2)

        with tempfile.TemporaryDirectory() as td:
            out_j = Path(td) / "parity.json"
            out_m = Path(td) / "parity.md"
            proc = subprocess.run(
                [
                    sys.executable, "-B",
                    str(PROJECT_ROOT / "scripts" / "benchmark_quant_parity.py"),
                    "--dry-run",
                    "--output-json", str(out_j),
                    "--output-md", str(out_m),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("parity_passed=True", proc.stdout)
            self.assertTrue(out_j.is_file())
            self.assertIn("Quantization Parity Benchmark Report", out_m.read_text(encoding="utf-8"))

    def test_run_end_to_end_cli_flags_sprint6(self) -> None:
        from pipeline.run_end_to_end import _build_arg_parser

        args = _build_arg_parser().parse_args([
            "--input", "scan.nii.gz",
            "--orchestrator",
            "--orchestrator-model", "e4b",
            "--dictation-audio", "rad_note.wav",
        ])
        self.assertTrue(args.orchestrator)
        self.assertEqual(args.orchestrator_model, "e4b")
        self.assertEqual(args.dictation_audio, "rad_note.wav")


if __name__ == "__main__":
    unittest.main()
