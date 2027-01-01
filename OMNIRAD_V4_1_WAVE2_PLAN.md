# OmniRad SI v4.1 — Wave 2 Architecture & Resource-Hardened Implementation Plan
## Sprints 4.5, 5, 6, and 7 (Plan Only — Pending Explicit Approval Before Code Execution)

**Baseline Verified (Wave 1.1 Hotfix):**
- `py_compile`: `74` files clean, `0` errors, `0` `__pycache__` directories.
- `pytest`: `81 passed, 1 skipped` (`0` failures, `0` errors) across `10` test modules.
- Live Tesla T4 (`14,913 MiB` usable VRAM) ceilings locked in `config/vlm_ceilings.json`:
  - `colab_t4` @ `70` tok/slice: `max_slices_per_pass=12` (`12.08 GB` peak, `<= 88%` headroom), `slab_slices_per_candidate=5`, `regional_context_slices=8`.
  - `colab_t4` @ `140` tok/slice: `max_slices_per_pass=6` (conservative pending live 140-tok profiling).
  - `hospital_24gb` @ `70 / 140` tok/slice: `max_slices_per_pass=96 / 48`.
- Runtime protections active via `pipeline/resource_guard.py`: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, CPU thread caps (`2` on `colab_t4`, `min(8, max(2, n//2))` on `hospital_24gb`), `num_workers=0/1`, `torch.cuda.ipc_collect()`, and `stage_resource_monitor` telemetry persisted in `audit_log.json["resource_telemetry"]`.

---

## 1. Non-Negotiable Wave 2 Resource & Precision Invariants

1. **Zero Silent Downgrading:** Native-resolution ROI crops remain disk-backed `np.float32` `memmap`s (`< 100 MB` active RAM per crop); deterministic calculations remain `float32`/`float64`. Missing optional weights emit `UnableToAssessFlag(MODEL_WEIGHTS_UNAVAILABLE)` — never fake normal results.
2. **Strict Single-Model Residency (GPU VRAM + System RAM):** Every heavy Wave 2 stage (`uniGradICON`, `MLDecoderHead`, `MedGemma 2 E4B / 26B MoE`, `MedASR`, `VoxTell`) executes strictly as `Load -> Infer -> Persist lightweight JSON/NIfTI -> Unload (del + gc.collect + torch.cuda.empty_cache + torch.cuda.ipc_collect) -> Verify via stage_resource_monitor`.
3. **Zero-Overhead Lazy Imports:** `unigradicon`, `sentence_transformers`, `medasr` / `transformers` audio, `26B MoE`, and `voxtell` are imported strictly inside their stage functions when explicitly invoked by CLI flag or input payload.
   - **Standard single-CT run (no prior scan, no voice audio, no 26B MoE):** **`0 MB` extra VRAM** and **`< 2.0 s` extra CPU latency** vs. Wave 1.1.
4. **External Deterministic Numeric Guard:** `pipeline/numeric_guard.py::enforce_numeric_guard()` remains outside the VLM, orchestrator, calibration, and LoRA loops as the final deterministic validator.
5. **Commercial-Clean & Research Isolation:** Zero production imports from `research_benchmarks/`; `tests/test_v31_clinical_governance.py` updated narrowly in Sprint 6 solely for configurable opt-in `MedGemma 2 26B MoE` in `config/profiles.py` and `pipeline/orchestrator.py` (blocked on `colab_t4`).

---

## 2. Per-Stage CPU / System RAM / GPU VRAM / Disk Budget Matrix

| Stage | Module / Trigger | Lazy? | `colab_t4` (2 vCPU, 12.7 GB RAM, 14.9 GB VRAM) | `hospital_24gb` (8+ vCPU, 32 GB RAM, 24 GB VRAM) | Post-Stage Cleanup |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **0. Startup & Ingest** | `input_gate`, `resource_guard`, `native_cache` memmap | Always | 2 thr, ~1.8 GB RAM, 0 MB VRAM, ~735 MB temp disk | <=8 thr, ~2.5 GB RAM, 0 MB VRAM, ~735 MB temp disk | `try...finally` deletes `native_cache/` on exit |
| **1a. Clinical Context** (S5) | `pipeline/clinical_context.py` (FHIR/text/PDF regex first) | Only if flag/file | 1 thr, <30 MB RAM, 0 MB VRAM, <0.2 s | 1 thr, <30 MB RAM, 0 MB VRAM, <0.2 s | Pure JSON dict retained (<50 KB) |
| **1b. Prior Registration** (S5) | `longitudinal_compare.py` (`uniGradICON`) | Only if `--prior-dicom` | 2 thr, ~2.2 GB RAM, ~4.5–6.5 GB VRAM (isolated before Stage 2!) | <=4 thr, ~3.0 GB RAM, ~6.5 GB VRAM | Unload + `ipc_collect()` -> <512 MB VRAM |
| **1c. Attribute Matching** (S5) | `attribute_embedder.py` (hashed-slot fallback or local encoder) | Only if prior exists | <50 MB RAM (fallback) / <400 MB (local), 0 MB VRAM, <0.05 s | <400 MB RAM, 0 MB VRAM, <0.05 s | Pure JSON delta table (<50 KB) |
| **2a. Coarse Organ Atlas** | `TotalSegmentator total` + `breasts` + `MONAI` fallback | Always | 2 thr, `nr_thr=1`, ~4.8 GB RAM peak, ~3.5–4.5 GB VRAM | <=4 thr, ~6.5 GB RAM peak, ~4.5 GB VRAM | Unload + `reclaim_stage_memory()` |
| **2b. Coarse ML-Decoder** (S4.5) | `coarse_global_ml_decoder.py` (<20 MB head) | Only if ckpt exists | <150 MB RAM, <400 MB VRAM, <0.4 s | <150 MB RAM, <400 MB VRAM, <0.15 s | Unload + `reclaim_stage_memory()` |
| **3. Native ROI Detectors** | `monai_lung_nodule` + `lymph_node_plugin` + `hu_candidate_adapter` | Always | 2 thr, <100 MB RAM/crop, ~1.5–2.5 GB VRAM | <=4 thr, <100 MB RAM/crop, ~2.5 GB VRAM | Unload + `reclaim_stage_memory()` |
| **4. Calibration + Pre-Extract** (S4.5) | `calibration.py` (<50 KB JSON) + PIL RGB slab pre-extract | Always | <100 MB RAM, 0 MB VRAM, <1 ms calibration | <100 MB RAM, 0 MB VRAM, <1 ms calibration | Free all 3D arrays BEFORE VLM load! |
| **5a. Regional VLM Verifier** | `MedGemma 2 E4B` (4-bit NF4 on T4 / BF16 on 24 GB) | Always | `chunk=1`, `<=12` slices/pass @ 70 tok -> **12.08 GB VRAM max** | `chunk=2`, `<=96` slices/pass -> **~16–19 GB VRAM** | Unload + `ipc_collect()` -> <512 MB VRAM |
| **5b. Orchestrator Tool Loop** (S6) | `orchestrator.py` (E4B default; 26B MoE opt-in on 24 GB+/80 GB) | Only if `--orchestrator` | E4B only (26B MoE hard-blocked on `colab_t4`!) | E4B BF16 or opt-in quantized 26B MoE | Strict tool-boundary unload |
| **6. MedASR Dictation** (S6) | `pipeline/asr/medasr_adapter.py` | Only if `--dictation-audio` | Runs AFTER VLM unload: ~1.2–2.0 GB VRAM, ~1.2 GB RAM | Runs AFTER VLM unload: ~2.0 GB VRAM | Unload + `ipc_collect()` |
| **7. Evidence Gate + Numeric Guard** | `evidence_gate.py` -> `numeric_guard.py` -> HTML/PDF/SR | Always | Pure Python, <30 MB RAM, 0 MB VRAM, <0.05 s | Pure Python, <30 MB RAM, 0 MB VRAM, <0.05 s | Complete `native_cache/` teardown |
| **Offline Only: LoRA / Quant / VoxTell** (S6/S7) | `scripts/train_medgemma_verifier_lora.py`, `research_benchmarks/voxtell_sandbox.py` | NEVER in prod run | **0 MB** runtime cost (offline scripts only) | **0 MB** runtime cost (offline scripts only) | Isolated from `pipeline/` |

---

## 3. Sprint-by-Sprint Detailed Specification

### Sprint 4.5 — Cross-Fitted Calibration (Youden's J + B2B Operating Points) & Coarse ML-Decoder Safety Net

#### Files to Modify / Create
- Modify: `pipeline/calibration.py`, `config/calibration/v4_default.json`, `pipeline/run_end_to_end.py`, `pipeline/report_exporter.py`
- Create: `pipeline/detectors/coarse_global_ml_decoder.py`, `scripts/train_coarse_ml_decoder.py`, `tests/test_v40_sprint4_5.py`

#### Key Contracts & Dataclasses
1. **Cross-Fitted Calibration (`pipeline/calibration.py`):**
   - Upgrade `fit_calibration_artifact(records, k_folds=5, min_positives=15, artifact_id=..., output_path=...)`:
     - Stratified K-fold split per `(detector_name, finding_category)` (pure Python deterministic PRNG seed).
     - Enforces `min_positives=15`: any class with `< 15` positive labels stays explicitly `status="UNCALIBRATED", calibration_sample_n=len(group), reason="insufficient_positives"`.
     - Evaluates `platt`, `temperature`, and `isotonic` (PAVA) out-of-fold using **Brier score** and **10-bin ECE**, automatically selecting the lowest out-of-fold Brier (tie-break: ECE) calibrator and refitting on full data.
     - Computes and serializes 3 operating thresholds per calibrated class:
       - `balanced_youden`: maximizes $J = \text{Sens} + \text{Spec} - 1$.
       - `high_sensitivity_screening`: highest threshold achieving $\text{Sens} \ge 0.95$.
       - `high_specificity_triage`: lowest threshold achieving $\text{Spec} \ge 0.95$.
   - Add `--operating-point balanced_youden|high_sensitivity_screening|high_specificity_triage` CLI flag to `pipeline/run_end_to_end.py`; propagate selected operating point + threshold into `CalibratedConfidence` metadata and HTML/JSON calibration badge.
   - **Efficiency:** Static JSON `< 50 KB`, load/lookup `< 1 ms`, `0 MB` VRAM.

2. **Coarse Global Multi-Label Safety Net (`pipeline/detectors/coarse_global_ml_decoder.py`):**
   - Fixed 8 coarse screen labels outside dedicated native-res detectors:
     `("pleural_effusion", "pericardial_effusion", "cardiomegaly", "diffuse_hepatic_steatosis", "ascites", "mediastinal_widening", "gross_thoracoabdominal_mass", "gross_osseous_lesion")`.
   - Lightweight query-based `MLDecoderHead` (`< 20 MB` weights, lazy-imported `torch`), consuming pooled `2.0 mm` coarse encoder/atlas features.
   - Implements `Base3DDetector` (`name="coarse_global_ml_decoder"`):
     - If checkpoint is missing: returns `status="SKIPPED_WEIGHTS"` with `UnableToAssessFlag(reason_code="MODEL_WEIGHTS_UNAVAILABLE")` — zero crash, zero fake normal.
     - Positive flags above the active operating-point threshold emit `CandidateFinding` objects tagged with `region` to trigger targeted Sprint 3 regional slabs **without overwriting** dedicated native-resolution detector metrics.
   - Offline trainer `scripts/train_coarse_ml_decoder.py`: implements Asymmetric Loss (`gamma_neg=4.0`, `gamma_pos=0.0`, `clip=0.05`) with `--dry-run` pure-Python/tiny-synthetic verification.

#### Test Strategy (`tests/test_v40_sprint4_5.py`)
- Stratified 5-fold cross-fitting selects optimal calibrator across `platt`/`temperature`/`isotonic`; verifies `min_positives=15` blocks premature calibration (`UNCALIBRATED`).
- Verifies `balanced_youden`, `high_sensitivity_screening` ($\text{Sens} \ge 0.95$), and `high_specificity_triage` ($\text{Spec} \ge 0.95$) thresholds serialize and drive `--operating-point`.
- Verifies `CoarseGlobalMLDecoderDetector` emits `MODEL_WEIGHTS_UNAVAILABLE` gracefully when weights are absent and emits properly routed `CandidateFinding`s with mock probabilities.
- Verifies `train_coarse_ml_decoder.py --dry-run` Asymmetric Loss gradient/value math (`gamma_neg=4.0`, `gamma_pos=0.0`, `clip=0.05`).

---

### Sprint 5 — Clinical Context Ingestion & Hybrid Attribute-Aware Longitudinal Engine

#### Files to Create / Modify
- Create: `pipeline/clinical_context.py`, `pipeline/attribute_embedder.py`, `pipeline/longitudinal_compare.py`, `tests/test_v40_sprint5.py`
- Modify: `pipeline/run_end_to_end.py` (CLI flags `--clinical-context`, `--prior-dicom`, `--prior-report`, `--allow-affine-fallback`), `pipeline/report_exporter.py` (Longitudinal RECIST table)

#### Key Contracts & Dataclasses
1. **`ClinicalContext` (`pipeline/clinical_context.py`):**
   - Fields: `oncology_history: Tuple[str, ...]`, `prior_surgeries: Tuple[str, ...]`, `egfr_ml_min: Optional[float]`, `renal_risk_flag: bool`, `tumor_markers: Dict[str, str]`, `indication_summary: str`, `prior_report_findings: Tuple[FindingAttributeRecord, ...]`, `source_types: Tuple[str, ...]`.
   - Deterministic parsers FIRST (zero VRAM): FHIR R4 JSON (`Condition`, `Procedure`, `Observation`, `DiagnosticReport`), free-text indication, prior radiology report text, and lab PDF text (lazy `pypdf`/`pdfplumber` only when PDF passed).
   - Optional text-only VLM extraction strictly behind `--enable-vlm-context-parse` (never loaded on default runs).

2. **`FindingAttributeRecord` (`pipeline/attribute_embedder.py` — QureRadEmbed pattern):**
   ```python
   @dataclass(frozen=True)
   class FindingAttributeRecord:
       finding_id: str
       source: Literal["current_3d", "prior_3d", "prior_report_text"]
       organ: str
       subregion_lobe: str
       laterality: Literal["left", "right", "bilateral", "midline", "unspecified"]
       finding_category: str
       morphology_attenuation: str
       max_diameter_mm: Optional[float]
       volume_cc: Optional[float]
       certainty_status: str
       polarity: Literal["present", "absent", "uncertain"]
   ```
   - **Hard Symbolic Compatibility Gate:** Before computing cosine similarity, strictly **block** pairing when:
     - `laterality` opposes (`left` vs `right`), OR
     - `organ` compartments mismatch (e.g., `liver` vs `lung`).
   - Pluggable lightweight local encoder (lazy `sentence_transformers` only if configured & installed) with deterministic zero-download **hashed-slot composite vector fallback** (`< 50 MB` RAM, `< 1 ms`).

3. **`LongitudinalComparisonResult` (`pipeline/longitudinal_compare.py`):**
   - **Mode 1 (`DICOM_DEFORMABLE_PLUS_ATTRIBUTE`):** When `--prior-dicom` is provided:
     - Lazily loads `uniGradICON` in an isolated stage **before** TotalSegmentator/MedGemma (`reclaim_stage_memory()` + `stage_resource_monitor` verify VRAM `< 512 MB` after unload).
     - Warps prior lesion masks into current CT grid; computes fused score `0.6 * warped_iou + 0.4 * attr_similarity` gated by the Hard Symbolic Gate; solves optimal pairing via pure-Python/SciPy Hungarian matching.
     - Computes deterministic **RECIST 1.1** max-diameter delta (`mm` & `%`), volumetric growth rate (`%/month`), and status: `NEW`, `STABLE`, `ENLARGING` (`>= +20%` and `>= +5 mm`), `REGRESSING` (`<= -30%`).
     - **Fail-safe default:** When `unigradicon` is unavailable, emits `status="UNABLE_TO_COMPARE"` with `UnableToAssessFlag`. Only allows `SimpleITK` 3D affine behind explicit `--allow-affine-fallback`, tagged `registration_method="simpleitk_affine_fallback"`, `deformable_registration_used=False`, with mandatory manual-verification warning.
   - **Mode 2 (`PRIOR_REPORT_ATTRIBUTE_ONLY`):** When only `--prior-report` text/PDF is available:
     - Runs deterministic attribute-slot matching tagged `registration_method="attribute_report_only"` with explicit non-volumetric disclosure.

#### Test Strategy (`tests/test_v40_sprint5.py`)
- FHIR R4 JSON + lab PDF/text eGFR extraction (`eGFR=34` sets `renal_risk_flag=True`) + prior report finding decomposition.
- Hard Symbolic Gate blocks `left kidney cyst` vs `right kidney cyst` and `liver mass` vs `lung mass` even with identical text.
- Hungarian matcher + RECIST 1.1 delta classification (`NEW`, `STABLE`, `ENLARGING`, `REGRESSING`).
- Fail-safe `UNABLE_TO_COMPARE` when `uniGradICON` is absent; `--allow-affine-fallback` warning flag check; `PRIOR_REPORT_ATTRIBUTE_ONLY` non-volumetric tag check.

---

### Sprint 6 — Tool-Calling Clinical Orchestrator, MedASR Dictation & Quantization Parity Benchmark

#### Files to Create / Modify
- Create: `pipeline/orchestrator.py`, `pipeline/asr/__init__.py`, `pipeline/asr/medasr_adapter.py`, `scripts/evaluate_medasr_wer.py`, `scripts/benchmark_quant_parity.py`, `tests/test_v40_sprint6.py`
- Modify: `config/profiles.py` (add opt-in `orchestrator_26b_model_id: Optional[str] = None`, `allow_26b_orchestrator: bool = False` on `colab_t4` / `True` on `hospital_24gb`), `tests/test_v31_clinical_governance.py` (narrow allowlist exception for configurable opt-in 26B MoE in `config/profiles.py` and `pipeline/orchestrator.py` only), `pipeline/run_end_to_end.py` (`--orchestrator`, `--dictation-audio`).

#### Key Contracts
1. **Read-Only Tool-Calling Orchestrator (`pipeline/orchestrator.py`):**
   - Exposes strictly read-only clinical tools (zero filesystem mutation, zero live weight modification):
     - `run_organ_segmentation`, `run_native_crop_detector`, `fetch_prior_comparison`, `query_clinical_context`, `verify_candidate_visual`.
   - Default model: `google/medgemma-2-E4B-it`. Opt-in configurable `MedGemma 2 26B MoE` allowed **only** on `hospital_24gb` / 80 GB — raises `RuntimeError` if requested on `colab_t4`.
   - Strict sequential VRAM unload between tool invocations (`reclaim_stage_memory()`).
   - **External Numeric Guard:** Orchestrator output always passes through `enforce_evidence_gate()` -> `enforce_numeric_guard()` outside the agent loop.

2. **MedASR English Radiology Dictation (`pipeline/asr/medasr_adapter.py` + `scripts/evaluate_medasr_wer.py`):**
   - Lazy-loads `MedASR` strictly when `--dictation-audio` is supplied, **after** MedGemma 2 unloads so audio and VLM never share GPU VRAM or CPU RAM.
   - Outputs structured `DictationTranscript` (`text`, `language="en"`, `latency_sec`, `addendum_sections`).
   - `scripts/evaluate_medasr_wer.py`: pure-Python Levenshtein Word Error Rate (WER) & medical-term accuracy evaluator tailored for Pakistani English radiologist accent cohorts (with `--dry-run` synthetic manifest test).

3. **Quantization Parity Benchmark (`scripts/benchmark_quant_parity.py`):**
   - Evaluates `E4B NF4` vs `E4B BF16` vs `26B MoE 4-bit` on sensitivity, false-positive rate, JSON schema adherence rate, latency, and peak VRAM; includes `--dry-run` CPU mode outputting validated JSON comparison table.

#### Test Strategy (`tests/test_v40_sprint6.py`)
- Tool-call loop executes read-only tools with mock model, asserts `26B MoE` is hard-blocked on `colab_t4`, verifies sequential unload callbacks, and asserts `enforce_numeric_guard()` runs externally after orchestrator output.
- Verifies `MedASR` adapter is never imported when `--dictation-audio` is omitted (lazy-load assertion via `sys.modules`).
- Verifies `evaluate_medasr_wer.py` exact WER math on sample English radiology transcripts and `benchmark_quant_parity.py --dry-run` JSON schema.

---

### Sprint 7 — Consent-Gated Offline Feedback Loop, 6:1 Asymmetric LoRA Trainer & Isolated Research Sandbox

#### Files to Create
- `pipeline/feedback_logger.py`
- `scripts/train_medgemma_verifier_lora.py`
- `research_benchmarks/voxtell_sandbox.py`
- `tests/test_v40_sprint7.py`

#### Key Contracts
1. **Consent-Gated Feedback Logger (`pipeline/feedback_logger.py`):**
   - **Fail-Closed Policy (`ValueError`):** Rejects writes unless `consent_verified=True`, `consent_record_id` is non-empty, AND `deidentified_study_id` is provided.
   - Rejects/scrubs raw PII keys (`PatientName`, `PatientBirthDate`, `PatientID`, `MRN`, `PIN`, `CNIC`, `Phone`, `Address`) and regex patterns (raw phone/CNIC/date-of-birth strings).
   - Appends versioned JSONL records (with optional Parquet export) capturing `decision in {"ACCEPT", "EDIT", "REJECT"}`, `diff_summary`, `reject_reason_code`, `finding_id`, `series_uid`, `z_slice`, `model_version`.
   - **Strictly Offline:** Zero online/live weight updates allowed anywhere in `pipeline/`.

2. **Offline 6:1 Asymmetric Presence LoRA Trainer (`scripts/train_medgemma_verifier_lora.py`):**
   - Consumes versioned JSONL/Parquet snapshots from `feedback_logger.py` offline only.
   - Implements `AsymmetricPresenceLoss` with configurable `--pos-token-weight` (default `6.0`, CLI sweepable e.g. `2.0,4.0,6.0`):
     - Weight `pos_token_weight` on positive presence/finding tokens.
     - Weight `1.0` on normal/artifact/boilerplate tokens.
     - Weight `-100` (masked) on prompt and padding tokens.
   - **Mandatory Post-LoRA Recalibration & Parity Gate:** Automatically calls `fit_calibration_artifact(...)` on a held-out validation split and rejects checkpoint promotion if out-of-fold false-positive rate inflates beyond `--max-fpr-delta` (default `+0.03`).
   - Supports `--dry-run` pure-Python/CPU test verifying exact token-weight mask construction.

3. **Isolated Research Sandbox (`research_benchmarks/voxtell_sandbox.py`):**
   - Standalone opt-in text-prompted segmentation sandbox strictly outside `pipeline/`, gated by explicit `--enable-research-sandbox`.
   - Zero imports from `research_benchmarks` anywhere in `pipeline/`, `config/`, or `ui/`.

#### Test Strategy (`tests/test_v40_sprint7.py`)
- Feedback logger fails closed (`ValueError`) on missing consent, empty `consent_record_id`, missing `deidentified_study_id`, or presence of raw PII (`PatientName`, `PatientBirthDate`, raw MRN/PIN).
- Valid consent-verified `ACCEPT`/`EDIT`/`REJECT` entries persist cleanly to versioned JSONL.
- `train_medgemma_verifier_lora.py --dry-run` verifies exact token-weight mask (`6.0` positive presence, `1.0` normal/boilerplate, `-100` prompt/pad) and post-LoRA recalibration parity gate blocking high-FPR promotion.
- **AST Zero-Production-Import Audit:** Parses every `.py` file under `pipeline/`, `config/`, and `ui/` using Python `ast` and asserts ZERO imports referencing `research_benchmarks` or `voxtell`.

---

## 4. Wave 2 Execution Order & Sign-Off Checkpoints

1. **Sprint 4.5** -> `py_compile` + `pytest` -> approve ->
2. **Sprint 5** -> `py_compile` + `pytest` -> approve ->
3. **Sprint 6** -> `py_compile` + `pytest` -> approve ->
4. **Sprint 7** -> `py_compile` + `pytest` -> full Wave 2 live Colab T4 / hospital 24 GB validation.

> **STATUS: PLAN ONLY — Awaiting explicit user approval before executing Sprint 4.5.**
