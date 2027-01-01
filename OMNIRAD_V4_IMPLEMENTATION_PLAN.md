# OmniRad SI v4.0 — Architecture Audit & Implementation Plan

> **Document Status:** `PART 1 — AWAITING HUMAN APPROVAL` (Zero production files modified)  
> **Repository:** `E:\antigravity\radiology-ai-workflow` (mirror: `G:\My Drive\radiology-ai-workflow`)  
> **Baseline Version:** `v3.1.7` (53 unit tests: 52 passed, 1 skipped `liver_0`; 59 `.py` files compiled)  
> **Target Profiles:** `colab_t4` (15–16 GB VRAM / 12.7 GB System RAM) and `hospital_24gb` (24 GB+ VRAM / 32 GB+ System RAM)

---

## Executive Summary

OmniRad SI v3.1.7 provides strong safety primitives (hard pre-inference OOD gate, sequential VRAM/RAM handoffs, `TotalSegmentator` single-threaded `fast=False` execution, `MedGemma 2 E4B` vision-tower micro-batching with audio-tower CPU offload, deterministic zero-VRAM HU biomarker detectors, external AST-sandboxed Numeric Guard, and finding-linked HTML/PDF visual galleries). However, five structural bottlenecks limit diagnostic sensitivity and clinical auditability on full Chest-Abdomen-Pelvis (CAP) oncology CT scans:

1. **Coarse global resampling (`2.0 mm` T4 / `1.5 mm` 24 GB)** discards sub-millimeter lung nodule, axillary/mediastinal lymph node, and subtle cortical/osseous detail before detection even runs.
2. **Fixed 24-slice axial stack** passed to `MedGemma 2 E4B` in a single whole-volume call under-samples CAP scans (typically 400–1,000 slices) and forces the VLM to act as a coarse primary finder rather than a high-resolution verifier.
3. **Pseudo-probabilistic agreement labels (`FULL_3_MODEL_CONSENSUS`, `PARTIAL_2_MODEL_CONSENSUS`)** conflate correlated model agreement with calibrated clinical probability and lack explicit `UNABLE_TO_ASSESS` states for unsegmented or out-of-FOV regions.
4. **One-shot report drafting without sentence-level evidence binding** allows prose sentences outside numeric tokens to survive without pointing to a concrete `series_uid`, `z_slice`, `mask_id`, detector, or verifier record.
5. **Missing CAP clinical capabilities:** breast/chest-wall segmentation, dedicated native-resolution lung nodule detection, FHIR/PDF clinical context ingestion, `uniGradICON` longitudinal RECIST tracking, read-only tool-calling orchestration (`E4B` / `26B MoE`), `MedASR` dictation/correction, consent-gated offline feedback telemetry, and an isolated `VoxTell` research sandbox.

This document specifies the exact v4.0 refactoring blueprint across **5 Core Replacements**, **7 Prioritized Additions**, **2 Cross-Cutting Validation Benchmarks**, and **7 Testable Sprints**.

---

## 1. Codebase Discovery & Bottleneck Audit (Step 1.1)

> **Path Note:** `pipeline/consensus_engine.py` exists at `pipeline/consensus_engine.py` (there is no `consensus/consensus_engine.py` directory in the current tree).

| Module (Lines) | Current Public Interfaces & Dataclasses | Observed v3.1.7 Bottlenecks / Gaps |
|---|---|---|
| [`config/profiles.py`](file:///E:/antigravity/radiology-ai-workflow/config/profiles.py) (164) | `HardwareProfileSpec`, `COMPUTE_PROFILES` (`colab_t4`, `hospital_24gb`), `get_compute_profile`, `route_clinical_module`, `route_3d_vlm_models` | Hard-locks `totalseg_task="total"` (no `breasts` opt-in), supports only `head_ich` / `abdomen` (no CAP regional passes), no `26B MoE` orchestrator slot, no dual-resolution spacing fields, no calibration artifact path. |
| [`pipeline/run_end_to_end.py`](file:///E:/antigravity/radiology-ai-workflow/pipeline/run_end_to_end.py) (1,139) | `release_memory`, `compute_abdomen_triage_priority`, `run_end_to_end_pipeline`, `_build_arg_parser`, `main` | Lines 438–453 overwrite `study.volume_hu` whenever `min(spacing) < 1.0` with isotropic `target_resample_spacing_mm` (`2.0 mm` / `1.5 mm`), permanently discarding native `0.625–1.25 mm` voxels. Runs a single VLM pass (`medgemma_slices` default 24). No clinical context, longitudinal prior comparison, feedback hook, or `UNABLE_TO_ASSESS` aggregation. |
| [`pipeline/ingest_preprocess.py`](file:///E:/antigravity/radiology-ai-workflow/pipeline/ingest_preprocess.py) (679) | `WindowPreset`, `StudyMetadata`, `PreprocessedStudy`, `KeySlicePaths`, `load_and_preprocess_ct`, `decode_nifti_header_text`, `save_preprocessed_outputs` | `PreprocessedStudy` holds only one in-memory `volume_hu` + `volume_normalized` grid. No disk-backed `np.memmap` native-resolution store or coordinate-mapping metadata between native and coarse grids. |
| [`pipeline/input_gate.py`](file:///E:/antigravity/radiology-ai-workflow/pipeline/input_gate.py) (393) | `OODGateResult`, `extract_dicom_gate_metadata`, `validate_study_input` | Validates `head_ich` and `abdomen` binary PASS/REJECT only; does not emit per-region `UNABLE_TO_ASSESS` flags (e.g., severe motion/streak artifact, out-of-FOV lung apices/pelvis, non-contrast phase limiting solid-organ lesion assessment). |
| [`pipeline/multi_series_engine.py`](file:///E:/antigravity/radiology-ai-workflow/pipeline/multi_series_engine.py) (729) | `SeriesTriageItem`, `classify_series_contrast_phase`, `triage_study_series`, `select_primary_reference_series`, `scan_study_directory`, `resample_volume_preserving_hu`, `build_resampled_affine`, `write_canonical_reference_nifti`, `coregister_phase_to_reference`, `load_and_coregister_secondary_series`, `compute_multiphase_enhancement_curve` | Sequential secondary loading (`np.float32` + `del` + `gc.collect()`) is memory-safe, but all series are resampled onto the single coarse canonical grid; no native-resolution reference handle or cross-study (`current` vs `prior`) registration hook. |
| [`pipeline/segment_measure.py`](file:///E:/antigravity/radiology-ai-workflow/pipeline/segment_measure.py) (339) | `BoundingBoxVoxel`, `SegmentationMeasurement`, `REGION_PATHOLOGY_PANELS`, `compute_foreground_probability_pct`, `compute_mask_measurements`, `save_mask_nifti`, `get_region_pathology_prompts` | Measures binary masks directly on whichever single volume grid was passed in; no `Base3DDetector` plugin interface, no native-res ROI cropping, no Breast subtask routing. |
| [`pipeline/adapters/totalsegmentator_adapter.py`](file:///E:/antigravity/radiology-ai-workflow/pipeline/adapters/totalsegmentator_adapter.py) (223) | `ALLOWED_COMMERCIAL_TOTALSEG_TASKS={"total"}`, `TOTALSEG_TOTAL_TO_CANONICAL`, `validate_totalsegmentator_task`, `TotalSegmentatorAdapter` | `validate_totalsegmentator_task` hard-raises `PermissionError` for any task other than `"total"`, blocking the `breasts` subtask required in v4.0. Also lacks explicit `UNABLE_TO_ASSESS` reporting for uncovered CAP anatomy (breast, axilla, chest wall). |
| [`pipeline/hu_biomarkers.py`](file:///E:/antigravity/radiology-ai-workflow/pipeline/hu_biomarkers.py) (1,555) | `DEFAULT_ORGAN_ID_TO_NAME`, `compute_hu_statistics`, `estimate_ct_contrast_phase`, `detect_intra_organ_calcifications`, `detect_intra_organ_cysts`, `detect_focal_hypodense_hepatic_masses`, `detect_extravesical_peritoneal_fluid`, `evaluate_pathology_plausibility`, `extract_multi_organ_biomarker_panel` | Strong deterministic logic (dual NumPy/pure-Python), but emits ad-hoc dicts instead of canonical `CandidateFinding` records with `source_detector`, `native_roi_bbox`, and `calibrated_confidence`. |
| [`pipeline/vlm/medgemma2_vlm.py`](file:///E:/antigravity/radiology-ai-workflow/pipeline/vlm/medgemma2_vlm.py) (894) | `MedGemma2VLM`, `encode_ct_slice_medgemma2_rgb`, `encode_abdomen_ct_slice_medgemma2_rgb`, `encode_head_ct_slice_medgemma2_rgb`, `select_prioritized_z_indices`, `install_vision_tower_microbatching`, `offload_unused_audio_tower`, `select_vision_chunk_size`, `strip_thinking_channel` | Vision micro-batching (`chunk=2` L4 / `1` T4) and audio offload solve the 9.09 GiB SDPA OOM, but `prepare_rgb_slice_pairs` still builds a single flat stack (`max_slices=24`) for the whole volume rather than region-by-region or candidate-centered multi-window verification (`VERIFIED_FINDING` / `LIKELY_ARTIFACT` / `INDETERMINATE`). No KV-cache profiling harness. |
| [`pipeline/consensus_engine.py`](file:///E:/antigravity/radiology-ai-workflow/pipeline/consensus_engine.py) (973) | `ModelObservationSummary`, `InterModelAgreement`, `ConsensusFinding`, `DiscordantFinding`, `PathologyConsensusItem`, `ConsensusReport`, `reconcile_three_model_consensus`, `is_pelvic_bladder_ascites_artifact` | Emits `FULL_3_MODEL_CONSENSUS`, `PARTIAL_2_MODEL_CONSENSUS`, `HIGH_CONFIDENCE_MULTI_MODEL`, `SINGLE_MODEL_FLAG_NEEDS_REVIEW` without calibration curves; treats correlated model agreement as confidence; has no `UNABLE_TO_ASSESS` list. |
| [`pipeline/report_drafter.py`](file:///E:/antigravity/radiology-ai-workflow/pipeline/report_drafter.py) (2,537) | `StructuredRadiologyReport`, `BlindedVisualAssessment`, `AuditVerificationResult`, `MedGemmaReportDrafter`, `build_rsna_findings_by_system`, `build_verified_impression`, `synthesize_differential_diagnoses`, `verify_report_consistency` | Oversized monolith (2,537 lines). Drafts free-form narrative prose in one shot without per-sentence `EvidenceLink` binding or an automated quarantine gate (`unverified_vlm_notes`). |
| [`pipeline/report_exporter.py`](file:///E:/antigravity/radiology-ai-workflow/pipeline/report_exporter.py) (1,402) | `select_ct_window_for_finding`, `render_finding_key_slice_png`, `render_triphasic_comparison_strip_png`, `generate_finding_visual_gallery`, `build_draft_report_html`, `_export_pdf_reportlab`, `export_draft_reports` | Renders finding-linked 2-panel galleries and triphasic strips, but HTML lacks interactive/anchor `finding_id` ↔ slice/mask evidence links, `UNABLE_TO_ASSESS` callout badges, `unverified_vlm_notes` quarantine box, longitudinal RECIST table, and radiologist `ACCEPT`/`EDIT`/`REJECT` hooks. |
| [`pipeline/visualize.py`](file:///E:/antigravity/radiology-ai-workflow/pipeline/visualize.py) (619) | `orient_slice_radiological`, `overlay_rl_markers`, `encode_ct_slice_medgemma_rgb`, `sample_equidistant_volume_slices`, `extract_informative_slices`, `render_pathology_finding_montage`, `render_multiphase_lesion_comparison` | `sample_equidistant_volume_slices` only supports uniform whole-volume sampling; no candidate-centered slab extraction from native-resolution `memmap` crops or regional windowing stacks. |
| [`pipeline/numeric_guard.py`](file:///E:/antigravity/radiology-ai-workflow/pipeline/numeric_guard.py) (422) | `validate_sandbox_ast`, `run_sandboxed_calculation`, `verify_report_numbers`, `enforce_numeric_guard` | Solid AST-whitelisted formula sandbox and `±0.2` numeric guard. **Preserve completely external to any LLM/orchestrator loop in v4.0** and extend allowed metrics cleanly to RECIST deltas and calibrated probabilities. |

### Existing Governance Test Constraints to Reconcile
- [`tests/test_v31_clinical_governance.py`](file:///E:/antigravity/radiology-ai-workflow/tests/test_v31_clinical_governance.py) currently enforces:
  1. `test_static_expulsion_audit_across_production_trees` bans regex tokens `(biomedparse|ct_chat|ct-chat|ct-clip|m3d_lamed|m3dlamed|med3dvlm|ctmr|\b26b\b|urdu|[\u0600-\u06ff])` across `pipeline/`, `config/`, and `ui/`. Adding opt-in `MedGemma 2 26B MoE` support in `config/profiles.py` and `pipeline/orchestrator.py` requires updating that allowlist/test explicitly upon plan approval.
  2. `test_totalsegmentator_apache_task_lock_and_head_rgb_and_profiles` asserts non-`total` tasks raise `PermissionError`. Enabling the `breasts` subtask requires updating `ALLOWED_TOTALSEG_TASKS = {"total", "breasts"}` (still blocking all other unapproved subtasks) and updating that test assertion upon plan approval.
- Existing `research_benchmarks/` already contains `biomedparse_legacy.py`, `ct_chat_3d.py`, and `general_3d_eval.py`. `voxtell_sandbox.py` will live cleanly inside `research_benchmarks/` with zero imports from `pipeline/`.

---

## 2. Core v4.0 Data Contracts (`pipeline/schemas.py`)

All v4.0 modules exchange strictly typed, JSON-serializable `@dataclass(frozen=True)` schemas (with `to_dict()` / `from_dict()` helpers and zero NumPy/PyTorch import requirements so offline Windows tests remain fast).

```python
from __future__ import annotations
from dataclasses import asdict, dataclass, field
from typing import Any, Dict, List, Literal, Optional, Tuple

AnatomicalRegion = Literal["thorax_breast_axilla", "abdomen", "pelvis_bones", "head_ich"]
VerifierStatus = Literal["VERIFIED_FINDING", "LIKELY_ARTIFACT", "INDETERMINATE", "SKIPPED"]
UnableReasonCode = Literal[
    "OUT_OF_FOV", "UNSEGMENTED_ANATOMY", "CONTRAST_PHASE_INCOMPATIBLE",
    "MOTION_OR_STREAK_DEGRADED", "LOW_SLICE_RESOLUTION", "MODEL_WEIGHTS_UNAVAILABLE",
    "OOD_REJECTED",
]
LongitudinalStatus = Literal["NEW", "STABLE", "ENLARGING", "REGRESSING", "UNABLE_TO_COMPARE"]
FeedbackDecision = Literal["ACCEPT", "EDIT", "REJECT"]


@dataclass(frozen=True)
class NativeVolumeRef:
    """Disk-backed memory-mapped native-resolution CT volume descriptor (0.625–1.25 mm)."""
    series_uid: str
    memmap_path: str                      # .npy / raw float32 memmap file on disk
    nifti_path: Optional[str]
    shape_xyz: Tuple[int, int, int]
    spacing_mm: Tuple[float, float, float]
    affine_4x4: Tuple[Tuple[float, ...], ...]
    dtype: str = "float32"
    contrast_phase: str = "indeterminate"
    orientation_axcodes: str = "RAS"
    size_bytes: int = 0


@dataclass(frozen=True)
class CalibratedConfidence:
    """Versioned calibrated confidence replacing pseudo-probabilistic agreement tiers."""
    raw_score: Optional[float]            # Native model score/logit/probability in [0, 1]
    calibrated_probability: Optional[float]  # Output of Platt / temperature / isotonic map in [0, 1]
    calibration_method: str               # "platt", "temperature", "isotonic", or "uncalibrated_passthrough"
    calibration_artifact_id: str          # e.g. "cal_lung_nodule_v1_2026-12"
    calibration_sample_n: int             # Cohort size behind calibration curve (0 if uncalibrated)
    uncertainty_band: Optional[Tuple[float, float]] = None  # e.g. (low, high) 95% CI
    status: Literal["CALIBRATED", "UNCALIBRATED", "DETERMINISTIC_RULE"] = "UNCALIBRATED"


@dataclass(frozen=True)
class UnableToAssessFlag:
    """Explicit non-speculation state when anatomy/pathology cannot be reliably evaluated."""
    region: str                           # e.g. "thorax_breast_axilla", "left_breast", "axillary_nodes"
    reason_code: UnableReasonCode
    detail: str
    affected_findings: Tuple[str, ...] = ()
    mitigation_note: str = ""


@dataclass(frozen=True)
class CandidateFinding:
    """Structured 3D detector / HU-rule proposal passed to native-res refinement and VLM verification."""
    finding_id: str                       # Deterministic UUID/hash: "{region}_{slug}_{z}_{idx}"
    region: AnatomicalRegion
    series_uid: str
    source_detector: str                  # e.g. "monai_lung_nodule_ct_detection", "det_hu_hepatic_mass"
    finding_type: str                     # e.g. "lung nodule", "focal hepatic mass", "breast mass"
    anatomical_location: str              # Host organ + subregion (e.g. "right hepatic lobe (mid-parenchyma)")
    bbox_xyz_coarse: Optional[Tuple[int, int, int, int, int, int]]
    bbox_xyz_native: Optional[Tuple[int, int, int, int, int, int]]
    centroid_xyz_native: Optional[Tuple[float, float, float]]
    peak_z_native: Optional[int]
    peak_z_coarse: Optional[int]
    max_3d_diameter_mm: Optional[float]
    axis_dimensions_mm: Optional[Tuple[float, float, float]]
    volume_cc: Optional[float]
    mean_hu: Optional[float]
    std_hu: Optional[float]
    hu_delta_vs_parenchyma: Optional[float]
    mask_id: Optional[str] = None         # Reference into run masks manifest
    mask_path: Optional[str] = None       # Saved NIfTI/NPZ mask path
    raw_score: Optional[float] = None
    calibrated_confidence: Optional[CalibratedConfidence] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class CandidateVerificationResult:
    """Output of MedGemma 2 inspecting a candidate-centered multi-window RGB slab stack."""
    finding_id: str
    verifier_model_id: str
    verifier_status: VerifierStatus
    artifact_subtype: Optional[str]       # "vessel", "collecting_system_contrast", "partial_volume", None
    clinical_description: str             # Concise, evidence-grounded wording (no invented numbers)
    slice_indices_inspected: Tuple[int, ...]
    tokens_per_slice: int                 # 70 or 140
    verifier_raw_score: Optional[float] = None
    thinking_trace: Optional[str] = None
    latency_sec: float = 0.0


@dataclass(frozen=True)
class EvidenceLink:
    """Mandatory provenance anchor bound to every positive sentence in a clinical draft report."""
    finding_id: str
    region: str
    series_uid: str
    z_slice: Optional[int]
    mask_id: Optional[str]
    measurement_value: Optional[float]
    measurement_unit: Optional[str]       # "mm", "cc", "HU", "%", "count"
    mean_hu: Optional[float]
    source_detector: str
    verifier_status: VerifierStatus
    calibrated_confidence: Optional[float]  # Calibrated probability [0, 1] or None if uncalibrated


@dataclass(frozen=True)
class EvidenceLinkedSentence:
    """Single positive clinical claim bound to >= 1 valid `EvidenceLink`."""
    sentence_id: str
    section: str                          # e.g. "thorax_breast_axilla", "abdomen", "impression"
    text: str
    evidence_links: Tuple[EvidenceLink, ...]
    quarantined: bool = False
    quarantine_reason: Optional[str] = None


@dataclass(frozen=True)
class EvidenceGateResult:
    """Deterministic post-generation gate enforcing zero ungrounded clinical claims."""
    passed: bool
    verified_sentences: Tuple[EvidenceLinkedSentence, ...]
    unverified_vlm_notes: Tuple[EvidenceLinkedSentence, ...]  # Quarantined sentences
    dropped_count: int
    quarantined_count: int
    violation_reasons: Tuple[str, ...]


@dataclass(frozen=True)
class ClinicalContextBundle:
    """Structured non-imaging clinical context parsed from FHIR R4 JSON, notes, and lab PDFs."""
    source_types: Tuple[str, ...]         # ("fhir_json", "free_text", "prior_report", "lab_pdf")
    oncology_history: Tuple[str, ...]
    primary_malignancy: Optional[str]
    surgical_history: Tuple[Dict[str, str], ...]   # [{"procedure": ..., "date": ..., "site": ...}]
    egfr_ml_min_173m2: Optional[float]
    creatinine_mg_dl: Optional[float]
    tumor_markers: Dict[str, Dict[str, Any]]       # {"CA15-3": {"value": 42.1, "unit": "U/mL", "date": ...}}
    active_indication: str
    prior_report_summary: Optional[str]
    extracted_warnings: Tuple[str, ...] = ()       # e.g. low eGFR contrast caution


@dataclass(frozen=True)
class LongitudinalLesionMatch:
    """RECIST 1.1 & volumetric change tracking for a single current <-> prior lesion pair."""
    current_finding_id: str
    prior_finding_id: Optional[str]
    status: LongitudinalStatus
    match_method: str                     # "warped_mask_iou", "hungarian_centroid", "unmatched_new"
    warped_iou: Optional[float]
    centroid_distance_mm: Optional[float]
    prior_max_diam_mm: Optional[float]
    current_max_diam_mm: Optional[float]
    recist_delta_mm: Optional[float]
    recist_delta_pct: Optional[float]
    prior_volume_cc: Optional[float]
    current_volume_cc: Optional[float]
    volume_delta_pct: Optional[float]
    doubling_time_days: Optional[float]
    interval_days: Optional[int]


@dataclass(frozen=True)
class FeedbackEvent:
    """Consent-gated, de-identified radiologist feedback record for offline retraining/calibration."""
    event_id: str
    timestamp_utc: str
    deidentified_study_id: str
    finding_id: Optional[str]
    decision: FeedbackDecision            # "ACCEPT", "EDIT", "REJECT"
    reject_reason_code: Optional[str]     # "FALSE_POSITIVE_VESSEL", "WRONG_SIZE", "MISSED_LESION", etc.
    original_text: str
    edited_text: Optional[str]
    text_diff: Optional[str]
    series_uid: Optional[str]
    z_slice: Optional[int]
    consent_verified: bool
    consent_record_id: str                # Required non-empty ID; logger rejects if consent_verified=False
    reviewer_role: str                    # e.g. "consultant_radiologist"
    pipeline_version: str = "4.0.0"
```

---

## 3. Five Core Architectural Replacements (Step 1.2A)

### Replacement 1: Fixed 24-Slice Sampling → Candidate-Guided, Region-by-Region Reading
- **Problem:** Uniformly sampling 24 slices across a 500–1,000 slice CAP scan leaves ~20–40 mm blind gaps, missing small nodules, axillary nodes, and thin pleural effusions.
- **Design:**
  - Partition CAP reading into three discrete anatomical passes driven by Stage 1 atlas Z-bounds:
    1. `thorax_breast_axilla`: Lung window (`W:1500, L:-600`) + soft-tissue (`W:400, L:50`) + breast/chest-wall ROI slices.
    2. `abdomen`: Soft-tissue (`W:400, L:50`) + Liver (`W:150, L:30`) + Portal-venous (`W:250, L:60`).
    3. `pelvis_bones`: Soft-tissue (`W:400, L:50`) + Bone (`W:2000, L:500`) + explicit `urinary_bladder` Z-range guardrail.
  - Within each pass, slice indices are chosen **dynamically** from: (a) every `CandidateFinding` peak Z ± neighbor context slices (`z-2, z-1, z, z+1, z+2` at native spacing for high-priority lesions), (b) HU anomaly peaks, and (c) sparse anatomical anchor coverage only for regions with zero detector proposals.
  - Support configurable `medgemma_max_soft_tokens` ∈ `{70, 140}` (leveraging MedGemma 2's up to 128K token context window).
  - Run `scripts/profile_vlm_kv_cache.py` (Section 6.2) to record the measured safe slice ceiling per GPU (`48 / 96 / 150 / 200 / 240` slices at `70` and `140` tokens/slice) into `config/vlm_ceilings.json`, enforcing hard runtime caps inside `MedGemma2VLM`.

### Replacement 2: Global 2.0 mm Resampling → Dual-Resolution Pipeline
- **Problem:** `run_end_to_end.py:438–453` destroys native resolution (`0.625–1.25 mm`) globally before detectors run.
- **Design:**
  - **Stream A (Coarse Canonical Atlas — `2.0 mm` T4 / `1.5 mm` 24 GB):** Used exclusively for whole-organ segmentation (`TotalSegmentator` `total` + `breasts`, MONAI WholeBody fallback), organ volumetry, contrast-phase estimation, and cross-phase registration initialization.
  - **Stream B (Native-Resolution Disk Memmap — `0.625–1.25 mm`):** `ingest_preprocess.py` writes the RAS-oriented, un-resampled float32 HU volume to `run_dir/native_cache/<series_uid>.memmap.npy` using `np.memmap(..., mode="w+")` and immediately returns a lightweight `NativeVolumeRef` descriptor. RAM footprint stays flat (~O(1 slice)) while preserving full voxel fidelity.
  - **Coordinate Bijection:** `coarse_to_native_bbox()` and `native_to_coarse_bbox()` transform bounding boxes and centroids deterministically via the exact `4x4` affine matrices (`inv(A_native) @ A_coarse`), eliminating integer-rounding drift across mixed-spacing modules.
  - **Cropped 3D ROIs:** `extract_native_roi_crop(native_ref, bbox_xyz_native, pad_mm=12.0)` slices only the needed sub-volume (e.g., lungs ~250×200×250, single lesion ~64×64×64, axilla, bone focus) directly from disk.

### Replacement 3: VLM as Primary Finder → VLM as Candidate Verifier & Explainer
- **Problem:** Asking MedGemma 2 to visually discover all lesions across a full CT produces missed lesions and false-positive prose (e.g., urinary bladder called ascites).
- **Design:**
  - Dedicated 3D detectors (MONAI `lung_nodule_ct_detection`, deterministic HU hepatic mass/cyst/calcification/bone/fluid detectors, lymph node plugin slot) emit `CandidateFinding` objects with verified 3D coordinates and exact measurements.
  - For each `CandidateFinding`, `pipeline/visualize.py` extracts a compact, candidate-centered **5-slice multi-window RGB slab stack** from the native-resolution `memmap` crop (`[z-2, z-1, z, z+1, z+2]` centered on `peak_z_native` with subtle target crosshair option on an auxiliary review frame or unannotated source + zoomed context).
  - `MedGemma2VLM.verify_candidate(candidate, slab_pairs, clinical_context)` emits a strict JSON `CandidateVerificationResult`:
    - `verifier_status`: `VERIFIED_FINDING` | `LIKELY_ARTIFACT` | `INDETERMINATE`
    - `artifact_subtype`: e.g. `vessel` | `collecting_system_contrast` | `partial_volume` | `pelvic_bladder_overlap` | `null`
    - `clinical_description`: concise clinical phrase referencing NO invented numbers (verified subsequently by `numeric_guard.py`).
  - Region-level blinded fallback review runs *only* to flag glaring gross abnormalities not proposed by any detector, and any such remark is strictly labeled `unverified_vlm_notes` unless anchored to a detector/segmentation mask.

### Replacement 4: Model-Agreement Tiers → Calibrated Per-Finding Confidence + `UNABLE_TO_ASSESS`
- **Problem:** `FULL_3_MODEL_CONSENSUS` implies independence and calibrated probability even though foundation models share public datasets and upstream organ masks.
- **Design:**
  - Retire `FULL_3_MODEL_CONSENSUS`, `PARTIAL_2_MODEL_CONSENSUS`, and `HIGH_CONFIDENCE_MULTI_MODEL` from v4.0 finding cards and JSON outputs (keep read-only legacy deserialization shim in `report_exporter.py` for pre-v4 archives).
  - Implement `pipeline/calibration.py` loading versioned calibration JSON artifacts (`config/calibration/v4_default.json`) mapping `(source_detector, finding_type)` raw scores to `CalibratedConfidence` via:
    - **Platt scaling** ($p = \sigma(a s + b)$),
    - **Temperature scaling** ($p = \sigma(\text{logit}(s) / T)$), or
    - **Isotonic regression** (piecewise-linear lookup knots `(x_i, y_i)`).
    - If no local validation cohort artifact exists yet for a detector, explicitly mark `status="UNCALIBRATED"` and `calibration_sample_n=0` — **never** invent a fake calibrated percentage.
  - Emit structured `UnableToAssessFlag` records whenever a region/finding is:
    - `OUT_OF_FOV` (e.g., lung apices missing on abdomen CT),
    - `UNSEGMENTED_ANATOMY` (e.g., `breasts` weights missing or TotalSegmentator subtask skipped),
    - `CONTRAST_PHASE_INCOMPATIBLE` (e.g., evaluating hypervascular HCC washout on plain non-contrast CT),
    - `MOTION_OR_STREAK_DEGRADED` (flagged by `input_gate.py` HU variance/streak check),
    - `LOW_SLICE_RESOLUTION` (e.g., slice thickness `> 3.0 mm` for small pulmonary nodules), or
    - `MODEL_WEIGHTS_UNAVAILABLE`.

### Replacement 5: One-Shot Report Drafting → Evidence-Linked Findings Contract + Evidence Gate
- **Problem:** Numeric Guard checks *numbers*, but does not stop a VLM from emitting an ungrounded qualitative claim (e.g., *"small retroperitoneal lymphadenopathy noted"* with no mask or slice anchor).
- **Design:**
  - Every positive finding sentence in `report_v4.json` must conform to `EvidenceLinkedSentence` with `len(evidence_links) >= 1`, where each `EvidenceLink` contains:
    `{finding_id, region, series_uid, z_slice, mask_id, measurement_value, measurement_unit, mean_hu, source_detector, verifier_status, calibrated_confidence}`.
  - Implement `pipeline/evidence_gate.py::run_evidence_gate(sentences, candidate_registry, verification_registry, study_series_uids)`:
    1. Rejects/quarantines any positive sentence missing an `EvidenceLink`.
    2. Validates that `finding_id` exists in `candidate_registry`, `series_uid` exists in the ingested study, `z_slice` lies inside volume bounds `[0, nz-1]`, and `measurement_value` agrees with the deterministic candidate record within `±0.2`.
    3. Negation-aware check: normal/negative sentences (*"No focal mass detected"*) may bind to a regional negative-coverage anchor; ungrounded positive claims are **moved into `unverified_vlm_notes`** (or dropped in strict mode `--strict-evidence-gate`).
    4. Runs strictly **before** HTML/PDF/DICOM-SR export and **after** `enforce_numeric_guard(...)`.
  - In `report_exporter.py`, render each verified sentence with a clickable anchor chip (`[F-01 · Z=42 · 38.5 mm · 42.0 HU]`) jumping straight to its key-slice card in the 2-column gallery, and render any quarantined items in a visually distinct amber `Unverified VLM Notes (Excluded from Primary Impression)` box.

---

## 4. Seven Prioritized Additions (Step 1.2B — In Execution Order)

### Addition 1: Clinical Context Ingestion (`pipeline/clinical_context.py`)
- **Inputs:** `--fhir-bundle <path.json>`, `--indication <text>`, `--prior-report <path.txt|.pdf>`, `--lab-pdf <path.pdf>`.
- **Architecture:**
  - Deterministic FHIR R4 JSON parser extracting `Condition`, `Procedure`, `Observation` (eGFR, serum creatinine, CEA, CA 15-3, CA 19-9, AFP, PSA), and `DiagnosticReport`.
  - Pure-Python PDF text extractor (`pypdf` / `pdfplumber` optional with clean fallback warning) + regex parsers for labs (`eGFR`, `Cr`, tumor markers) and surgical dates.
  - Optional MedGemma 2 E4B text-only normalization pass for unstructured oncology history (outputs strict JSON validated against `ClinicalContextBundle`; zero invented lab values).
  - Injects context into: (a) **regional routing** (e.g., breast cancer history prioritizes `thorax_breast_axilla` + `breasts` subtask + bone metastasis screen), (b) **contrast safety warnings** (e.g., `eGFR < 30`), and (c) **candidate verification prompts**.

### Addition 2: Prior-Scan Longitudinal Comparison (`pipeline/longitudinal_compare.py`)
- **Inputs:** `--prior-input <dicom_dir|nifti>` (optional) or Orthanc `QIDO-RS` prior study lookup.
- **Registration:** Integrates `uniGradICON` (`unigradicon` 3D deformable registration, sequential VRAM handoff with affine fallback via `SimpleITK` if `unigradicon` is not installed/compatible).
- **Deterministic Lesion Matching:**
  1. Warp prior lesion masks into current CT coordinate space using the `uniGradICON` deformation field.
  2. Compute pairwise `warped_iou` and physical `centroid_distance_mm` matrix.
  3. Solve optimal 1-to-1 matching via Hungarian algorithm (`scipy.optimize.linear_sum_assignment` with greedy fallback in pure Python).
  4. Thresholds: `NEW` (no prior match), `ENLARGING` (RECIST `>= +20%` and `>= +5 mm`, or volume `>= +25%`), `REGRESSING` (RECIST `<= -30%`), `STABLE` (otherwise). Compute volumetric doubling time when `interval_days > 0`.
  5. Record `LongitudinalComparisonReport` and expose `RECIST` deltas to `numeric_guard.py` and the HTML longitudinal table.

### Addition 3: Dedicated 3D Detectors & Breast Coverage (`pipeline/detectors/`)
- **`pipeline/detectors/base.py`:** Abstract `Base3DDetector` (`name`, `target_region`, `requires_native_res`, `is_available()`, `load()`, `detect(native_ref, organ_atlas, context) -> List[CandidateFinding]`, `unload()`).
- **`pipeline/detectors/monai_lung_nodule.py`:** Wraps MONAI `lung_nodule_ct_detection` RetinaNet 3D bundle operating strictly on **native-resolution (~1 mm) lung crops** derived from Stage 1 lung masks (padded +12 mm), mapping 3D box detections back to full native/coarse coordinates and computing exact HU stats. Emits `UNABLE_TO_ASSESS(MODEL_WEIGHTS_UNAVAILABLE)` if bundle weights are absent.
- **TotalSegmentator `breasts` Subtask (`pipeline/adapters/totalsegmentator_adapter.py`):** Extend `ALLOWED_TOTALSEG_TASKS` from `{"total"}` to `{"total", "breasts"}` (opt-in via `--enable-breasts` or auto-enabled on CAP/oncology `thorax_breast_axilla` passes). Maps left/right breast parenchyma + chest wall into the canonical atlas and runs deterministic hypodense/hyperdense focal screening; if disabled or absent, emits `UNABLE_TO_ASSESS(region="breasts", reason_code="UNSEGMENTED_ANATOMY")`.
- **`pipeline/detectors/lymph_node_plugin.py`:** Clean `Base3DDetector` stub for an axillary/mediastinal/retroperitoneal lymph node 3D detector (pluggable checkpoint slot; emits `UNABLE_TO_ASSESS(UNSEGMENTED_ANATOMY)` until weights are supplied).
- **`pipeline/detectors/hu_candidate_adapter.py`:** Wraps existing v3.1.5 deterministic HU detectors (`detect_focal_hypodense_hepatic_masses`, `detect_intra_organ_cysts`, `detect_intra_organ_calcifications`, `detect_extravesical_peritoneal_fluid`) to emit typed `CandidateFinding` records.

### Addition 4: Tool-Calling Clinical Orchestrator (`pipeline/orchestrator.py`)
- **Supported Backends:**
  - `colab_t4`: `google/medgemma-2-E4B-it` (4-bit NF4, strict sequential execution).
  - `hospital_24gb` / `80gb`: `google/medgemma-2-E4B-it` (BF16) or opt-in `google/medgemma-2-26B-A4B-it` (4-bit NF4 on 24 GB / BF16 on 80 GB).
- **Read-Only Tool Registry (Strictly Bounded):**
  1. `run_organ_segmentation(region, include_breasts)`
  2. `run_native_crop_detector(detector_name, region, bbox_xyz_native)`
  3. `fetch_prior_comparison(finding_id)`
  4. `query_clinical_context(field_name)`
  5. `verify_candidate_visual(finding_id, tokens_per_slice)`
- **Hard Guardrails:**
  - Max tool steps cap (`max_steps=12`) with deterministic fallback to fixed sequential pipeline if JSON tool call parsing fails.
  - Zero write/delete/shell/network-mutation tools exposed.
  - **External Validators:** `enforce_numeric_guard(...)` and `run_evidence_gate(...)` execute **outside** the orchestrator loop after the agent terminates and cannot be bypassed or disabled by tool calls.

### Addition 5: Radiologist Voice Dictation & Correction (`pipeline/asr/medasr_adapter.py`)
- **Model:** Integrates `google/medasr` (dedicated English radiology ASR) instead of MedGemma's audio encoder for dictating report corrections, addenda, and feedback reasons.
- **Adapter API:** `MedASRAdapter(model_id="google/medasr", device="cpu"|"cuda")` with `load()`, `transcribe(audio_wav_path) -> Dict[str, Any]`, `unload()`, and medical punctuation/measurement post-processing (`"three point five centimeters"` → `"3.5 cm"` verified without mutating dictated values).
- **Local Accent Benchmark (`scripts/evaluate_medasr_wer.py`):** Evaluates Word Error Rate (WER), Character Error Rate (CER), and radiology/numeric term recall across a local manifest of Pakistani English radiologist dictation clips (`audio_path, reference_transcript, speaker_id`) before clinical deployment.

### Addition 6: "Ask the Scan" Research Sandbox (`research_benchmarks/voxtell_sandbox.py`)
- **Strict Isolation:** Standalone CLI/API script using `VoxTell` text-prompted 3D segmentation strictly inside `research_benchmarks/`.
- **Zero Production Imports:** Automated test `tests/test_v40_architecture.py::test_research_sandbox_isolation` parses the AST of every file under `pipeline/`, `config/`, and `ui/` and asserts zero imports or runtime references to `voxtell`, `research_benchmarks`, or `LesionLocator`.
- **Explicit Exclusion:** `LesionLocator` is **not** integrated anywhere in the repository.

### Addition 7: Offline Radiologist Feedback Loop (`pipeline/feedback_logger.py`)
- **API:** `FeedbackLogger.log_decision(event: FeedbackEvent)` enforcing:
  - Hard rejection (`ValueError`) if `consent_verified is not True` or `consent_record_id` is empty.
  - De-identification validation (blocks raw patient name/MRN fields via key denylist and regex check).
  - Writes append-only versioned JSONL (`data/feedback/feedback_events_v4.jsonl`) + optional Parquet snapshot export (`export_parquet_snapshot()` using `pyarrow` when installed, JSONL manifest fallback otherwise).
  - Stores unified text diff (`difflib.unified_diff`) for `EDIT` events and controlled `reject_reason_code` vocabulary for `REJECT` events.
- **Offline-Only Guarantee:** Strictly prohibits live/online model weight updates or automatic calibration mutation during clinical inference.

---

## 5. Sequential VRAM & System RAM Budgets

Every GPU model executes strictly inside a `load() → infer() → unload()` block with `release_memory()` (`gc.collect()`, `torch.cuda.empty_cache()`, Linux `libc.malloc_trim(0)`).

| Pipeline Stage | `colab_t4` (15–16 GB VRAM / 12.7 GB RAM) | `hospital_24gb` (24 GB+ VRAM / 32 GB+ RAM) | Notes |
|---|---|---|---|
| 1. Dual-Res Ingest (`memmap` + `2.0/1.5 mm` grid) | 0.0 GB VRAM / ~1.8 GB RSS | 0.0 GB VRAM / ~2.5 GB RSS | Native volume streamed to disk `np.memmap`; only 1 raw series in RAM at a time. |
| 2. Stage 1: `TotalSegmentator` (`total`, optional `breasts`) | ~2.5–3.8 GB VRAM / ~4.2 GB RSS | ~2.5–4.0 GB VRAM / ~5.0 GB RSS | `fast=False`, `nr_thr_resamp=1`, `nr_thr_saving=1`; sequential subtask unload. |
| 3. Stage 2: Native Crop Detectors (`lung_nodule_ct_detection` + HU) | ~2.0–3.2 GB VRAM / ~3.0 GB RSS | ~2.5–3.8 GB VRAM / ~4.0 GB RSS | Runs only on cropped native lung ROI (~1 mm); HU detectors use 0 VRAM. |
| 4. Stage 2b (Optional): `uniGradICON` Prior Registration | ~3.0–4.5 GB VRAM / ~4.5 GB RSS | ~3.5–5.0 GB VRAM / ~5.5 GB RSS | Unloaded completely before VLM starts; `SimpleITK` affine fallback on RAM spike. |
| 5. Stage 3: `MedGemma 2 E4B` Regional Verifier | ~5.0–7.5 GB VRAM (NF4, `chunk=1`, `70 tok/slice`) | ~10.0–15.5 GB VRAM (BF16, `chunk=2`, `70/140 tok/slice`) | Audio tower offloaded to CPU; hard slice ceiling enforced from `vlm_ceilings.json`. |
| 5b. Stage 3 (Opt-in 24 GB): `MedGemma 2 26B MoE` Orchestrator | Disabled (exceeds T4) | ~16.5–19.5 GB VRAM (4-bit NF4, `chunk=1–2`) | Optional via `--orchestrator-model 26b_moe`; benchmarked via `benchmark_quant_parity.py`. |
| 6. Stage 4: Calibration + Evidence Gate + Numeric Guard | 0.0 GB VRAM / ~1.2 GB RSS | 0.0 GB VRAM / ~1.5 GB RSS | Pure deterministic Python/stdlib + NumPy. |
| 7. Optional Dictation: `MedASR` (post-report addendum) | ~0.6–1.2 GB VRAM (or CPU) | ~0.6–1.2 GB VRAM (or CPU) | Loaded only after VLM unload when user supplies dictation audio. |

---

## 6. Cross-Cutting Validation & Quantization Parity Plan (Step 1.3)

### 6.1 Quantization Parity Benchmark (`scripts/benchmark_quant_parity.py`)
- Compares three model configurations on a local labeled CT evaluation manifest (`manifest.jsonl` containing scan path, ground-truth findings, bboxes, expected schema fields):
  1. `e4b_nf4` (`google/medgemma-2-E4B-it`, 4-bit NF4, `colab_t4` baseline)
  2. `e4b_bf16` (`google/medgemma-2-E4B-it`, BF16, `hospital_24gb` baseline)
  3. `moe26b_nf4` (`google/medgemma-2-26B-A4B-it`, 4-bit NF4, `hospital_24gb` orchestrator candidate)
- Metrics emitted to `parity_report.json` + Markdown summary table:
  - Candidate verification **Sensitivity** & **Specificity** (`VERIFIED_FINDING` vs `LIKELY_ARTIFACT`)
  - **False-Positive Rate** per scan
  - **JSON Schema Adherence Rate** (% valid `CandidateVerificationResult` outputs on first pass)
  - **Evidence Gate Pass Rate** & **Numeric Guard Violation Rate**
  - Median latency per candidate and peak VRAM (MiB).
- Includes `--dry-run` mode using deterministic fixtures for CI/offline verification.

### 6.2 VLM KV-Cache VRAM & Latency Profiler (`scripts/profile_vlm_kv_cache.py`)
- Sweeps slice counts **`[24, 64, 128, 192, 240]`** × visual token budgets **`[70, 140]`** tokens/slice (plus `48, 96, 150, 200` optional custom list via `--slice-counts`).
- For each `(slice_count, tokens_per_slice)` point:
  - Measures: model-load VRAM, peak vision-tower VRAM (`vision_chunk_size`), peak prefill/KV-cache VRAM, prefill latency, decode latency (128 tokens), and `OK` vs `OOM_CAUGHT`.
  - Records recommended safe ceiling (`peak_vram <= 0.85 * total_vram`) into `config/vlm_ceilings.json` keyed by GPU tier (`t4_16gb`, `l4_24gb`, `rtx4090_24gb`, `a100_80gb`).
- Supports `--dry-run` analytical KV-cache estimation when CUDA is unavailable (for offline unit tests).

---

## 7. File-by-File Modification Matrix & 7-Sprint Execution Roadmap

| Sprint | Files Created | Files Modified | Key Config / CLI Additions | Verification Gate |
|---|---|---|---|---|
| **Sprint 1** — Dual-Res Ingestion & Core Contracts | `pipeline/schemas.py`, `tests/test_v40_sprint1.py` | `pipeline/ingest_preprocess.py`, `pipeline/multi_series_engine.py`, `config/profiles.py` | `--dual-res`, `--native-cache-dir`; `native_cache_enabled`, `coarse_spacing_mm` | `py_compile`, `pytest` (schema round-trip, `memmap` fidelity, affine bijection), dry-run smoke |
| **Sprint 2** — Native-Res Detectors & Breast Subtask | `pipeline/detectors/__init__.py`, `pipeline/detectors/base.py`, `pipeline/detectors/monai_lung_nodule.py`, `pipeline/detectors/lymph_node_plugin.py`, `pipeline/detectors/hu_candidate_adapter.py`, `tests/test_v40_sprint2.py` | `pipeline/adapters/totalsegmentator_adapter.py`, `pipeline/segment_measure.py`, `config/profiles.py`, `tests/test_v31_clinical_governance.py` (allow `breasts`) | `--enable-breasts`, `--detectors lung_nodule,hu`; `ALLOWED_TOTALSEG_TASKS={"total","breasts"}` | `py_compile`, `pytest` (crop coords, breast opt-in/blocking, `UNABLE_TO_ASSESS` when weights absent) |
| **Sprint 3** — Regional VLM Verifier & KV Profiler | `scripts/profile_vlm_kv_cache.py`, `config/vlm_ceilings.json`, `tests/test_v40_sprint3.py` | `pipeline/vlm/medgemma2_vlm.py`, `pipeline/visualize.py`, `pipeline/input_gate.py` | `--region-passes thorax_breast_axilla,abdomen,pelvis_bones`, `--max-soft-tokens {70,140}`, `--verifier-mode` | `py_compile`, `pytest` (5-slice slab extraction, verifier JSON parsing, KV-cache dry-run sweep) |
| **Sprint 4** — Calibration, `UNABLE_TO_ASSESS` & Evidence Gate | `pipeline/calibration.py`, `config/calibration/v4_default.json`, `pipeline/evidence_gate.py`, `tests/test_v40_sprint4.py` | `pipeline/consensus_engine.py`, `pipeline/report_drafter.py`, `pipeline/report_exporter.py`, `pipeline/numeric_guard.py` | `--calibration-artifact`, `--strict-evidence-gate` | `py_compile`, `pytest` (Platt/temp/isotonic math, ungrounded sentence quarantine, clickable HTML links) |
| **Sprint 5** — Clinical Context & Longitudinal Compare | `pipeline/clinical_context.py`, `pipeline/longitudinal_compare.py`, `tests/test_v40_sprint5.py` | `pipeline/run_end_to_end.py`, `pipeline/report_exporter.py` | `--fhir-bundle`, `--prior-report`, `--lab-pdf`, `--prior-input`, `--disable-unigradicon` | `py_compile`, `pytest` (FHIR/lab parsing, RECIST/volume delta math, Hungarian matching, end-to-end dry-run) |
| **Sprint 6** — Tool-Calling Orchestrator, MedASR & Quant Parity | `pipeline/orchestrator.py`, `pipeline/asr/__init__.py`, `pipeline/asr/medasr_adapter.py`, `scripts/evaluate_medasr_wer.py`, `scripts/benchmark_quant_parity.py`, `tests/test_v40_sprint6.py` | `config/profiles.py`, `pipeline/run_end_to_end.py`, `tests/test_v31_clinical_governance.py` (opt-in `26b` allowlist update) | `--orchestrator {none,e4b,26b_moe}`, `--dictation-audio` | `py_compile`, `pytest` (read-only tool guard, external Numeric Guard cannot be bypassed, WER calc, parity dry-run) |
| **Sprint 7** — Offline Feedback Loop & VoxTell Sandbox | `pipeline/feedback_logger.py`, `research_benchmarks/voxtell_sandbox.py`, `tests/test_v40_sprint7.py` | `pipeline/report_exporter.py` (UI review action hook metadata) | `--feedback-log-dir`, `--consent-record-id` | `py_compile`, `pytest` (consent gate, de-ID check, diff JSONL/Parquet export, AST import-isolation test) |

### Mandatory Per-Sprint Definition of Done
Every sprint must verify and report:
1. Exact files created/modified.
2. `python -B -m py_compile` (0 errors, 0 `__pycache__`) and `pytest` / `unittest` suite results (all prior v2.0–v3.1.7 tests remain green unless explicitly updated in the matrix above).
3. Confirmation that `colab_t4` sequential `release_memory()` handoffs and the external `enforce_numeric_guard()` remain intact.
4. Any new CLI flags or config keys added, followed by clean mirror sync to `G:\My Drive\radiology-ai-workflow`.

---

## 8. Open Technical Questions for Architectural Sign-Off

Please confirm your decisions on the following before Sprint 1 begins:

1. **Governance Expulsion Test Exceptions (`tests/test_v31_clinical_governance.py`):**
   - Confirm approval to update `test_static_expulsion_audit_across_production_trees` to permit opt-in `google/medgemma-2-26B-A4B-it` strictly inside `config/profiles.py` and `pipeline/orchestrator.py` (keeping all other banned tokens—`biomedparse`, `ct_chat`, `m3d_lamed`, `med3dvlm`, `ctmr`, `urdu`—strictly blocked).
   - Confirm approval to expand `ALLOWED_TOTALSEG_TASKS` from `{"total"}` to `{"total", "breasts"}` in `pipeline/adapters/totalsegmentator_adapter.py`.
2. **Evidence Gate Strictness Default:** Should ungrounded positive VLM sentences default to **`quarantine`** (visible in a separate `Unverified VLM Notes` section excluded from primary Impression) or **`drop`** (silently removed from exported report while logged to `audit_log.json`)? *(Recommended: `quarantine` by default, `--strict-evidence-gate` for `drop`.)*
3. **Native-Resolution `memmap` Disk Retention:** Full CAP native CT volumes (`512×512×700 float32`) occupy ~735 MB each on disk. Should `native_cache/` be automatically deleted at the end of a run (after masks/gallery/crops are saved) on `colab_t4` and retained optionally via `--keep-native-cache` on `hospital_24gb`? *(Recommended: auto-clean on `colab_t4`, retain on `hospital_24gb` for interactive viewer/re-analysis.)*
4. **Initial Calibration Artifact Behavior:** Until a locally curated Pakistani CT validation cohort is labeled for Platt/isotonic fitting, should `pipeline/calibration.py` pass raw scores through marked explicitly as `status="UNCALIBRATED", calibration_sample_n=0`? *(Recommended: yes — zero fabricated calibration curves.)*
5. **`uniGradICON` Fallback on CPU/T4:** If `unigradicon` weights or VRAM are unavailable, should `longitudinal_compare.py` fall back to `SimpleITK` 3D affine registration (clearly tagged `registration_backend="simpleitk_affine_fallback"`) or emit `UNABLE_TO_COMPARE`? *(Recommended: `SimpleITK` affine fallback with explicit badge + elevated `centroid_distance_mm` tolerance review warning.)*
6. **Breast Parenchyma / Oncology Trigger:** Should the TotalSegmentator `breasts` subtask run on **all** CAP/thorax studies or only when `--enable-breasts` or breast-oncology clinical context is detected? *(Recommended: auto-enable on `thorax_breast_axilla` / breast-oncology context, overridable via `--enable-breasts` / `--disable-breasts`.)*
7. **Feedback Export PII Policy:** Should `feedback_logger.py` require a SHA-256 salted `deidentified_study_id` plus non-empty `consent_record_id` and raise `ValueError` otherwise? *(Recommended: yes — fail closed.)*
