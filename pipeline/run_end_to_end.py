"""
Commercial-Clean, Regulatory-Ready Multi-Module 3D CT Clinical Orchestrator (`pipeline/run_end_to_end.py`, v3.1).

Supports strictly two CT-only clinical modules under two hardware profiles (`colab_t4`, `hospital_24gb`):
  - **Module 1 (Primary Ship Target): `--module head_ich` (Adult Non-Contrast Head CT ICH Triage)**
      Input Gate (OOD) -> Pillar0-HeadCT -> nnU-Net v2 (or 45-90 HU fallback) -> Sandboxed Calc ->
      MedGemma 2 E4B (Brain 3-window RGB, English only) -> Numeric Guard -> QMS Audit -> Draft/DICOM-SR
  - **Module 2 (Secondary Rollout): `--module abdomen` (Abdominal CT Quantitative Copilot)**
      Input Gate + Multi-Series Co-Reg -> TotalSegmentator (`total` Apache-2.0) / MONAI WholeBody ->
      Merlin 3D + nnU-Net v2 + Deterministic HU Gates -> MedGemma 2 E4B (Abdomen 3-window RGB) ->
      Numeric Guard -> QMS Audit -> Draft/DICOM-SEG/DICOM-SR

Strict Sequential VRAM Lifecycle: at most 1 neural network in GPU VRAM at any moment.
Zero quarantined research models, zero MRI checkpoints, and zero non-English templates.
"""

from __future__ import annotations

import argparse
import contextlib
import ctypes
import gc
import json
import sys
import time
import traceback
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import (
    COMPUTE_PROFILES,
    ORCHESTRATOR_MODEL_CHOICES,
    ORCHESTRATOR_MODEL_E4B,
    get_compute_profile,
    load_config,
    route_clinical_module,
)
from pipeline.adapters import NNUNetV2TaskAdapter, TotalSegmentatorAdapter
from pipeline.adapters.totalsegmentator_adapter import (
    segment_breasts_subtask,
    should_enable_breasts_subtask,
)
from pipeline.audit_logger import QMSAuditLogger, compute_model_checksum
from pipeline.calibration import CalibrationAdapter, VALID_OPERATING_POINTS
from pipeline.attribute_embedder import finding_dict_to_attribute_record
from pipeline.clinical_context import ingest_clinical_context
from pipeline.evidence_gate import build_evidence_registry, enforce_evidence_gate
from pipeline.longitudinal_compare import compare_longitudinal_dicom, compare_longitudinal_report_only
from pipeline.detectors import (
    CoarseGlobalMultiLabelDetector,
    DeterministicHUCandidateDetector,
    LymphNode3DDetectorPlugin,
    MonaiLungNodule3DDetector,
    run_unified_detector_queue,
)
from pipeline.detectors.coarse_global_ml_decoder import extract_pooled_coarse_features
from pipeline.detectors.hu_candidate_adapter import deduplicate_canonical_findings
from pipeline.resource_guard import (
    configure_runtime_efficiency,
    reclaim_stage_memory,
    stage_resource_monitor,
)
from pipeline.consensus_engine import (
    compute_3d_spatial_dice_pct,
    reconcile_three_model_consensus,
    save_consensus_json,
)
from pipeline.dicom_export import (
    DicomExportResult,
    export_masks_to_dicom_seg,
    export_report_to_dicom_sr,
    push_clinical_exports_to_orthanc,
)
from pipeline.dicom_ingest import strip_phi_from_metadata_dict
from pipeline.hu_biomarkers import DEFAULT_ORGAN_ID_TO_NAME
from pipeline.ingest_preprocess import (
    CT_WINDOW_PRESETS,
    load_and_preprocess_ct,
    managed_native_cache,
)
from pipeline.input_gate import (
    derive_input_gate_unable_flags,
    extract_dicom_gate_metadata,
    reconcile_contrast_phase_unable_flags,
    validate_study_input,
)
from pipeline.schemas import CandidateFinding
from pipeline.multi_series_engine import (
    build_resampled_affine,
    coregister_phase_to_reference,
    load_and_coregister_secondary_series,
    prepare_dual_resolution_volume,
    resample_volume_preserving_hu,
    scan_study_directory,
    select_primary_reference_series,
    write_canonical_reference_nifti,
)
from pipeline.nnunet_baseline import NNUNetOrMonaiSegmenter
from pipeline.numeric_guard import enforce_numeric_guard, run_sandboxed_calculation
from pipeline.pacs_client import OrthancDICOMwebClient, PACSConnectionConfig
from pipeline.report_drafter import (
    MedGemmaReportDrafter,
    build_rsna_findings_by_system,
    build_verified_impression,
    normalize_organ_measurements,
    synthesize_differential_diagnoses,
    validate_structured_report_dict,
    verify_report_consistency,
)
from pipeline.report_exporter import (
    export_draft_reports,
    generate_finding_visual_gallery,
    reconcile_gallery_finding_ids,
)
from pipeline.segment_measure import REGION_PATHOLOGY_PANELS, compute_mask_measurements, save_mask_nifti
from pipeline.stage1_anatomy import merge_canonical_organ_atlases, run_stage1_anatomy
from pipeline.stage2_detection import run_stage2_detection
from pipeline.stage3_segmentation import run_stage3_segmentation
from pipeline.stage4_classification import run_stage4_classification
from pipeline.vlm import (
    MedGemma2VLM,
    Merlin3DModel,
    Pillar0HeadCTAdapter,
    VLMVolumePrediction,
    compute_head_ich_triage_priority,
    load_vlm_ceiling_spec,
    release_cuda_memory,
)
from pipeline.visualize import (
    extract_informative_slices,
    preextract_all_v4_regional_packages,
    render_multiphase_lesion_comparison,
    sample_equidistant_volume_slices,
)


def _get_process_rss_gb() -> float:
    """Measure current process CPU RSS memory in GiB across Linux and Windows."""
    try:
        import psutil  # type: ignore

        return float(psutil.Process().memory_info().rss) / (1024 ** 3)
    except Exception:
        pass

    if sys.platform.startswith("linux"):
        try:
            with open("/proc/self/status", "r", encoding="utf-8") as f:
                for line in f:
                    if line.startswith("VmRSS:"):
                        parts = line.split()
                        if len(parts) >= 2:
                            return float(parts[1]) / (1024 ** 2)
        except Exception:
            pass
    elif sys.platform == "win32":
        try:
            class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
                _fields_ = [
                    ("cb", ctypes.c_uint32),
                    ("PageFaultCount", ctypes.c_uint32),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = _PROCESS_MEMORY_COUNTERS()
            pmc.cb = ctypes.sizeof(pmc)
            kernel32 = ctypes.windll.kernel32
            kernel32.GetCurrentProcess.restype = ctypes.c_void_p
            handle = kernel32.GetCurrentProcess()
            get_pmi = ctypes.windll.psapi.GetProcessMemoryInfo
            get_pmi.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
            get_pmi.restype = ctypes.c_int
            if get_pmi(handle, ctypes.byref(pmc), pmc.cb):
                return float(pmc.WorkingSetSize) / (1024 ** 3)
        except Exception:
            pass
    return 0.0


def release_memory(stage_name: str) -> Dict[str, Any]:
    """
    Reclaim Python objects, return freed arena pages to OS on Linux (`malloc_trim(0)`),
    empty CUDA cache, and emit live CPU RSS + GPU VRAM telemetry.
    """
    gc.collect()
    vram_gb = 0.0
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            if hasattr(torch.cuda, "ipc_collect"):
                torch.cuda.ipc_collect()
            vram_gb = float(torch.cuda.memory_allocated(0)) / (1024 ** 3)
    except ImportError:
        pass

    if sys.platform.startswith("linux"):
        try:
            libc = ctypes.CDLL("libc.so.6")
            libc.malloc_trim(0)
        except Exception:
            pass

    rss_gb = _get_process_rss_gb()
    print(f"[MEM] {stage_name} | CPU RSS: {rss_gb:.2f} GB | GPU VRAM: {vram_gb:.2f} GB", flush=True)
    return {
        "stage": str(stage_name),
        "cpu_rss_gb": round(rss_gb, 2),
        "gpu_vram_gb": round(vram_gb, 2),
    }


PIPELINE_VERSION = "4.1.1"


def compute_abdomen_triage_priority(
    stage4_payload: Optional[Dict[str, Any]],
    organ_panel: Optional[Dict[str, Any]] = None,
    module: str = "abdomen",
) -> str:
    """
    Escalate abdomen/CAP triage priority to `PRIORITY_FOCAL_HEPATIC_MASS_REVIEW` whenever
    any solid/hypovascular/hypervascular hepatic mass >= 10.0 mm is detected in Stage 4 or
    `hepatic_mass_findings`. Otherwise returns `ROUTINE_CAP_REVIEW` for `cap` and
    `ROUTINE_ABDOMEN_REVIEW` for `abdomen`.
    """
    hepatic_cats = {"focal_hepatic_mass_or_lesion", "solid_hypodense_mass", "hypervascular_mass"}
    if isinstance(stage4_payload, dict):
        for item in stage4_payload.get("classified_findings", []) or []:
            if not isinstance(item, dict):
                continue
            cat = str(item.get("lesion_category") or "")
            fname = str(item.get("finding_name") or "").lower()
            sub = str(item.get("subregion_location") or "").lower()
            diam = item.get("largest_diameter_mm")
            is_liver_target = ("liver" in fname or "hepatic" in fname or "liver" in sub or "hepatic" in sub)
            if cat in hepatic_cats and is_liver_target and diam is not None and float(diam) >= 10.0:
                return "PRIORITY_FOCAL_HEPATIC_MASS_REVIEW"

    if isinstance(organ_panel, dict):
        for hm in organ_panel.get("hepatic_mass_findings", []) or []:
            if isinstance(hm, dict) and hm.get("max_3d_diameter_mm") is not None and float(hm["max_3d_diameter_mm"]) >= 10.0:
                return "PRIORITY_FOCAL_HEPATIC_MASS_REVIEW"

    return "ROUTINE_CAP_REVIEW" if str(module or "").strip().lower() == "cap" else "ROUTINE_ABDOMEN_REVIEW"


def _gpu_vram_snapshot(stage_label: str) -> Dict[str, Any]:
    try:
        import torch

        if not torch.cuda.is_available():
            return {"stage": stage_label, "cuda_available": False}
        return {
            "stage": stage_label,
            "cuda_available": True,
            "device": torch.cuda.get_device_name(0),
            "allocated_mb": round(torch.cuda.memory_allocated(0) / (1024 ** 2), 2),
            "reserved_mb": round(torch.cuda.memory_reserved(0) / (1024 ** 2), 2),
        }
    except ImportError:
        return {"stage": stage_label, "cuda_available": False}


def _evaluate_against_ground_truth(
    pred_mask_xyz: Any,
    gt_mask_nifti_path: Path,
    spacing_mm: Tuple[float, float, float],
    prompt: str,
) -> Dict[str, Any]:
    import numpy as np
    import torch
    from monai.metrics import compute_dice, compute_hausdorff_distance
    from monai.transforms import Compose, EnsureChannelFirst, LoadImage, Orientation

    if not gt_mask_nifti_path.is_file():
        raise FileNotFoundError(f"Ground-truth mask file not found: {gt_mask_nifti_path}")

    gt_loader = Compose(
        [
            LoadImage(reader="NibabelReader", image_only=True, ensure_channel_first=False),
            EnsureChannelFirst(channel_dim="no_channel"),
            Orientation(axcodes="RAS"),
        ]
    )
    gt_tensor_raw = gt_loader(str(gt_mask_nifti_path))
    gt_bool = (np.asarray(gt_tensor_raw)[0] > 0).astype(np.uint8)
    pred_bool = (np.asarray(pred_mask_xyz) > 0).astype(np.uint8)

    gt_metrics = compute_mask_measurements(
        binary_mask=gt_bool,
        spacing_mm=spacing_mm,
        prompt=prompt,
        mask_nifti_path=str(gt_mask_nifti_path),
        model_name="Expert Ground Truth",
    )
    pred_t = torch.from_numpy(pred_bool[None, None, ...]).float()
    gt_t = torch.from_numpy(gt_bool[None, None, ...]).float()
    dice_val = float(compute_dice(y_pred=pred_t, y=gt_t, include_background=False).item())
    hd95_mm: Optional[float] = None
    if pred_bool.sum() > 0 and gt_bool.sum() > 0:
        hd_tensor = compute_hausdorff_distance(
            y_pred=pred_t, y=gt_t, include_background=False, percentile=95.0, spacing=spacing_mm
        )
        hd95_mm = round(float(hd_tensor.item()), 4)
    pred_vol_cc = float(pred_bool.sum() * spacing_mm[0] * spacing_mm[1] * spacing_mm[2] / 1000.0)
    vol_diff_cc = round(pred_vol_cc - gt_metrics.volume_cc, 4)
    return {
        "ground_truth_mask_path": str(gt_mask_nifti_path),
        "dice_score": round(dice_val, 4),
        "hd95_mm": hd95_mm,
        "ground_truth_measurement": gt_metrics.to_dict(),
        "volume_diff_cc": vol_diff_cc,
        "volume_relative_error_pct": round(abs(vol_diff_cc) / gt_metrics.volume_cc * 100.0, 2) if gt_metrics.volume_cc > 0 else None,
    }


def run_end_to_end_pipeline(
    input_scan_path: Optional[str | Path] = None,
    prompt: Optional[str] = None,
    pathology_prompt: Optional[str] = None,
    window_preset: Optional[str] = None,
    clinical_indication: Optional[str] = None,
    output_run_dir: Optional[str | Path] = None,
    ground_truth_mask_path: Optional[str | Path] = None,
    threshold: float = 0.5,
    slice_batch_size: int = 4,
    enable_merlin: Optional[bool] = None,
    anonymize_dicom: bool = False,
    region: Optional[str] = None,
    auto_pathology_sweep: bool = True,
    medgemma_slices: int = 24,
    pathology_prob_threshold: float = 0.55,
    min_lesion_cc: float = 0.15,
    medgemma_model_id: Optional[str] = None,
    profile: str = "colab_t4",
    module: str = "head_ich",
    pacs_url: Optional[str] = None,
    study_uid: Optional[str] = None,
    pacs_user: Optional[str] = None,
    pacs_password: Optional[str] = None,
    push_pacs: bool = False,
    export_dicom_seg: bool = False,
    export_dicom_sr: bool = False,
    enable_thinking: bool = False,
    max_soft_tokens: Optional[int] = None,
    enable_sandbox_calcs: bool = True,
    multi_series: bool = False,
    temp_dir: Optional[str | Path] = None,
    keep_native_cache: bool = False,
    disable_dual_res: bool = False,
    enable_breasts: Optional[bool] = None,
    detectors: Optional[str] = None,
    region_passes: Optional[str] = None,
    max_candidates_per_region: Optional[int] = None,
    disable_vlm_verifier: bool = False,
    strict_evidence_gate: bool = False,
    calibration_artifact: Optional[str | Path] = None,
    operating_point: str = "balanced_youden",
    fhir_json: Optional[str | Path] = None,
    lab_pdf: Optional[str | Path] = None,
    prior_report: Optional[str | Path] = None,
    prior_dicom: Optional[str | Path] = None,
    allow_affine_fallback: bool = False,
    enable_orchestrator: bool = False,
    orchestrator_model: str = ORCHESTRATOR_MODEL_E4B,
    dictation_audio: Optional[str | Path] = None,
    enable_merlin_report_gen: bool = False,
) -> Dict[str, Path]:
    """Execute the OmniRad SI v4.0 / v3.1 3D CT Co-Pilot pipeline with guaranteed native-cache cleanup."""
    profile_spec = get_compute_profile(profile)
    run_tag = (
        Path(output_run_dir).name
        if output_run_dir is not None
        else f"{module}_{datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S')}"
    )
    with managed_native_cache(
        temp_dir=temp_dir,
        run_tag=run_tag,
        profile=profile_spec.name,
        keep_native_cache=keep_native_cache,
    ) as native_cache_dir:
        return _run_end_to_end_pipeline_impl(
            input_scan_path=input_scan_path,
            prompt=prompt,
            pathology_prompt=pathology_prompt,
            window_preset=window_preset,
            clinical_indication=clinical_indication,
            output_run_dir=output_run_dir,
            ground_truth_mask_path=ground_truth_mask_path,
            threshold=threshold,
            slice_batch_size=slice_batch_size,
            enable_merlin=enable_merlin,
            anonymize_dicom=anonymize_dicom,
            region=region,
            auto_pathology_sweep=auto_pathology_sweep,
            medgemma_slices=medgemma_slices,
            pathology_prob_threshold=pathology_prob_threshold,
            min_lesion_cc=min_lesion_cc,
            medgemma_model_id=medgemma_model_id,
            profile=profile,
            module=module,
            pacs_url=pacs_url,
            study_uid=study_uid,
            pacs_user=pacs_user,
            pacs_password=pacs_password,
            push_pacs=push_pacs,
            export_dicom_seg=export_dicom_seg,
            export_dicom_sr=export_dicom_sr,
            enable_thinking=enable_thinking,
            max_soft_tokens=max_soft_tokens,
            enable_sandbox_calcs=enable_sandbox_calcs,
            multi_series=multi_series,
            disable_dual_res=disable_dual_res,
            native_cache_dir=native_cache_dir,
            enable_breasts=enable_breasts,
            detectors=detectors,
            region_passes=region_passes,
            max_candidates_per_region=max_candidates_per_region,
            disable_vlm_verifier=disable_vlm_verifier,
            strict_evidence_gate=strict_evidence_gate,
            calibration_artifact=calibration_artifact,
            operating_point=operating_point,
            fhir_json=fhir_json,
            lab_pdf=lab_pdf,
            prior_report=prior_report,
            prior_dicom=prior_dicom,
            allow_affine_fallback=allow_affine_fallback,
            enable_orchestrator=enable_orchestrator,
            orchestrator_model=orchestrator_model,
            dictation_audio=dictation_audio,
            enable_merlin_report_gen=enable_merlin_report_gen,
        )


def _run_end_to_end_pipeline_impl(
    input_scan_path: Optional[str | Path] = None,
    prompt: Optional[str] = None,
    pathology_prompt: Optional[str] = None,
    window_preset: Optional[str] = None,
    clinical_indication: Optional[str] = None,
    output_run_dir: Optional[str | Path] = None,
    ground_truth_mask_path: Optional[str | Path] = None,
    threshold: float = 0.5,
    slice_batch_size: int = 4,
    enable_merlin: Optional[bool] = None,
    anonymize_dicom: bool = False,
    region: Optional[str] = None,
    auto_pathology_sweep: bool = True,
    medgemma_slices: int = 24,
    pathology_prob_threshold: float = 0.55,
    min_lesion_cc: float = 0.15,
    medgemma_model_id: Optional[str] = None,
    profile: str = "colab_t4",
    module: str = "head_ich",
    pacs_url: Optional[str] = None,
    study_uid: Optional[str] = None,
    pacs_user: Optional[str] = None,
    pacs_password: Optional[str] = None,
    push_pacs: bool = False,
    export_dicom_seg: bool = False,
    export_dicom_sr: bool = False,
    enable_thinking: bool = False,
    max_soft_tokens: Optional[int] = None,
    enable_sandbox_calcs: bool = True,
    multi_series: bool = False,
    disable_dual_res: bool = False,
    native_cache_dir: Optional[Path] = None,
    enable_breasts: Optional[bool] = None,
    detectors: Optional[str] = None,
    region_passes: Optional[str] = None,
    max_candidates_per_region: Optional[int] = None,
    disable_vlm_verifier: bool = False,
    strict_evidence_gate: bool = False,
    calibration_artifact: Optional[str | Path] = None,
    operating_point: str = "balanced_youden",
    fhir_json: Optional[str | Path] = None,
    lab_pdf: Optional[str | Path] = None,
    prior_report: Optional[str | Path] = None,
    prior_dicom: Optional[str | Path] = None,
    allow_affine_fallback: bool = False,
    enable_orchestrator: bool = False,
    orchestrator_model: str = ORCHESTRATOR_MODEL_E4B,
    dictation_audio: Optional[str | Path] = None,
    enable_merlin_report_gen: bool = False,
) -> Dict[str, Path]:
    """Internal implementation executed inside `managed_native_cache(...)`."""
    import numpy as np
    import torch

    cfg = load_config(apply_env=True)
    profile_spec = get_compute_profile(profile)
    cal_adapter = CalibrationAdapter.from_json_path(calibration_artifact, operating_point=operating_point)
    runtime_eff = configure_runtime_efficiency(profile=profile_spec.name, cuda_active=bool(torch.cuda.is_available()))
    resource_telemetry: List[Dict[str, Any]] = []
    if profile_spec.name in {"colab_t4", "hospital_24gb"} and not torch.cuda.is_available():
        print(
            "[WARNING] CUDA GPU not detected — running on CPU; "
            "switch Colab Runtime -> Change runtime type -> T4 GPU",
            flush=True,
        )
    route_cfg = route_clinical_module(module=module, profile=profile_spec.name)
    mod_name = route_cfg["module"]

    # v4.1 Sprint 6: Optional lazy orchestrator validation (fail-fast before any model load)
    orchestrator_inst: Any = None
    orchestrator_trace_payload: Optional[Dict[str, Any]] = None
    if enable_orchestrator:
        from pipeline.orchestrator import ClinicalToolOrchestrator, resolve_orchestrator_model

        resolve_orchestrator_model(profile=profile_spec.name, orchestrator_model=orchestrator_model)
        orchestrator_inst = ClinicalToolOrchestrator(
            profile=profile_spec.name,
            orchestrator_model=orchestrator_model,
            audit_bucket=resource_telemetry,
        )

    default_prompt = "intracranial hemorrhage" if mod_name == "head_ich" else "liver"
    default_window = "brain" if mod_name == "head_ich" else "soft_tissue"
    default_region = "head" if mod_name == "head_ich" else ("chest_abdomen" if mod_name == "cap" else "abdomen")
    default_indication = (
        "Non-contrast Adult Head CT triage for acute intracranial hemorrhage."
        if mod_name == "head_ich"
        else (
            "Contrast-enhanced Chest-Abdomen-Pelvis (CAP) CT evaluation including breasts, chest wall, axillary/mediastinal lymph nodes, lungs, abdomen, pelvis, and bones."
            if mod_name == "cap"
            else "Abdominal CT evaluation for organ morphology, enhancement, and focal lesions."
        )
    )
    eff_prompt = prompt or default_prompt
    eff_window = window_preset or default_window
    eff_region = region or default_region
    eff_indication = clinical_indication or default_indication

    # v4.1 Sprint 5: Deterministic-first Clinical Context Ingestion (zero VRAM, lazy PDF)
    clinical_context_payload: Dict[str, Any] = ingest_clinical_context(
        indication=eff_indication,
        fhir_json_path=fhir_json,
        lab_pdf_path=lab_pdf,
        prior_report_path=prior_report,
    )
    if enable_breasts is None and clinical_context_payload.get("breast_oncology_detected"):
        enable_breasts = True
    longitudinal_payload: Dict[str, Any] = {}

    pacs_client: Optional[OrthancDICOMwebClient] = None
    if input_scan_path is None:
        if not (pacs_url and study_uid):
            raise ValueError("Provide `--input` OR both `--pacs-url` and `--study-uid`.")
        pacs_cfg = PACSConnectionConfig(url=pacs_url, username=pacs_user, password=pacs_password)
        pacs_client = OrthancDICOMwebClient(config=pacs_cfg)
        pull_dir = (cfg.data.raw_studies_dir / f"pacs_{study_uid}").resolve()
        pacs_client.retrieve_study(study_uid=study_uid, output_dir=pull_dir)
        scan_path = pull_dir
        multi_series = True
    else:
        scan_path = Path(input_scan_path).expanduser().resolve()
        if pacs_url:
            pacs_client = OrthancDICOMwebClient(
                config=PACSConnectionConfig(url=pacs_url, username=pacs_user, password=pacs_password)
            )

    stem = scan_path.name.replace(".nii.gz", "").replace(".nii", "")
    safe_prompt = "_".join(eff_prompt.lower().strip().split())
    if output_run_dir is not None:
        run_dir = Path(output_run_dir).expanduser().resolve()
    else:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        run_dir = (cfg.data.outputs_dir / f"{stem}_{mod_name}_{timestamp}").resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    run_id = run_dir.name

    audit_logger = QMSAuditLogger(audit_dir=cfg.data.data_root / "audit")
    ood_gate_path = run_dir / "ood_gate.json"
    audit_log_path = run_dir / "audit_log.json"

    def _persist_early_audit(status_label: str, error_text: Optional[str] = None) -> None:
        try:
            payload: Dict[str, Any] = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "pipeline_version": PIPELINE_VERSION,
                "module": mod_name,
                "profile": profile_spec.name,
                "runtime_efficiency": runtime_eff,
                "resource_telemetry": resource_telemetry,
                "status": status_label,
            }
            if error_text:
                payload["error"] = error_text
            audit_log_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        except Exception:
            pass

    try:
        return _run_end_to_end_pipeline_stages(
            cfg=cfg,
            profile_spec=profile_spec,
            cal_adapter=cal_adapter,
            runtime_eff=runtime_eff,
            resource_telemetry=resource_telemetry,
            route_cfg=route_cfg,
            mod_name=mod_name,
            eff_prompt=eff_prompt,
            eff_window=eff_window,
            eff_region=eff_region,
            eff_indication=eff_indication,
            clinical_context_payload=clinical_context_payload,
            enable_breasts=enable_breasts,
            orchestrator_inst=orchestrator_inst,
            pacs_client=pacs_client,
            scan_path=scan_path,
            stem=stem,
            run_dir=run_dir,
            run_id=run_id,
            audit_logger=audit_logger,
            ood_gate_path=ood_gate_path,
            audit_log_path=audit_log_path,
            persist_early_audit=_persist_early_audit,
            pathology_prompt=pathology_prompt,
            ground_truth_mask_path=ground_truth_mask_path,
            enable_merlin=enable_merlin,
            anonymize_dicom=anonymize_dicom,
            medgemma_slices=medgemma_slices,
            min_lesion_cc=min_lesion_cc,
            medgemma_model_id=medgemma_model_id,
            study_uid=study_uid,
            push_pacs=push_pacs,
            export_dicom_seg=export_dicom_seg,
            export_dicom_sr=export_dicom_sr,
            enable_thinking=enable_thinking,
            max_soft_tokens=max_soft_tokens,
            enable_sandbox_calcs=enable_sandbox_calcs,
            multi_series=multi_series,
            disable_dual_res=disable_dual_res,
            native_cache_dir=native_cache_dir,
            detectors=detectors,
            region_passes=region_passes,
            max_candidates_per_region=max_candidates_per_region,
            disable_vlm_verifier=disable_vlm_verifier,
            strict_evidence_gate=strict_evidence_gate,
            calibration_artifact=calibration_artifact,
            fhir_json=fhir_json,
            lab_pdf=lab_pdf,
            prior_report=prior_report,
            prior_dicom=prior_dicom,
            allow_affine_fallback=allow_affine_fallback,
            dictation_audio=dictation_audio,
            enable_merlin_report_gen=enable_merlin_report_gen,
        )
    except Exception as exc:
        reclaim_stage_memory()
        _persist_early_audit("FAILED_EXCEPTION", f"{type(exc).__name__}: {exc}")
        raise


def _run_end_to_end_pipeline_stages(
    *,
    cfg: Any,
    profile_spec: Any,
    cal_adapter: Any,
    runtime_eff: Dict[str, Any],
    resource_telemetry: List[Dict[str, Any]],
    route_cfg: Dict[str, Any],
    mod_name: str,
    eff_prompt: str,
    eff_window: str,
    eff_region: str,
    eff_indication: str,
    clinical_context_payload: Dict[str, Any],
    enable_breasts: Optional[bool],
    orchestrator_inst: Any,
    pacs_client: Optional[OrthancDICOMwebClient],
    scan_path: Path,
    stem: str,
    run_dir: Path,
    run_id: str,
    audit_logger: QMSAuditLogger,
    ood_gate_path: Path,
    audit_log_path: Path,
    persist_early_audit: Any,
    pathology_prompt: Optional[str],
    ground_truth_mask_path: Optional[str | Path],
    enable_merlin: Optional[bool],
    anonymize_dicom: bool,
    medgemma_slices: int,
    min_lesion_cc: float,
    medgemma_model_id: Optional[str],
    study_uid: Optional[str],
    push_pacs: bool,
    export_dicom_seg: bool,
    export_dicom_sr: bool,
    enable_thinking: bool,
    max_soft_tokens: Optional[int],
    enable_sandbox_calcs: bool,
    multi_series: bool,
    disable_dual_res: bool,
    native_cache_dir: Optional[Path],
    detectors: Optional[str],
    region_passes: Optional[str],
    max_candidates_per_region: Optional[int],
    disable_vlm_verifier: bool,
    strict_evidence_gate: bool,
    calibration_artifact: Optional[str | Path],
    fhir_json: Optional[str | Path],
    lab_pdf: Optional[str | Path],
    prior_report: Optional[str | Path],
    prior_dicom: Optional[str | Path],
    allow_affine_fallback: bool,
    dictation_audio: Optional[str | Path],
    enable_merlin_report_gen: bool = False,
) -> Dict[str, Path]:
    import numpy as np
    import torch

    orchestrator_trace_payload: Optional[Dict[str, Any]] = None
    longitudinal_payload: Dict[str, Any] = {}

    # -------------------------------------------------------------------------
    # Stage 0a: Multi-Series Study Triage & Primary Series Resolution
    # -------------------------------------------------------------------------
    multiphase_summary: Optional[Dict[str, Any]] = None
    primary_series_path = scan_path
    if scan_path.is_dir():
        subdirs = [d for d in scan_path.iterdir() if d.is_dir()]
        if multi_series or len(subdirs) >= 2:
            try:
                multiphase_summary = scan_study_directory(scan_path)
                kept = multiphase_summary.get("kept_series") or []
                primary_ref = select_primary_reference_series(kept)
                if primary_ref and primary_ref.get("series_path"):
                    primary_series_path = Path(primary_ref["series_path"])
            except Exception as exc:
                print(f"[WARN] Multi-series triage skipped ({type(exc).__name__}: {exc}).")

    # -------------------------------------------------------------------------
    # Stage 0b: MANDATORY PRE-INFERENCE OOD INPUT GATE (Header Check)
    # -------------------------------------------------------------------------
    gate_meta = extract_dicom_gate_metadata(primary_series_path)
    ood_header = validate_study_input(module=mod_name, dicom_metadata=gate_meta)
    if not ood_header.passed:
        ood_gate_path.write_text(json.dumps(ood_header.to_dict(), indent=2), encoding="utf-8")
        audit_logger.log_inference_run(
            run_id=run_id,
            module=mod_name,
            profile=profile_spec.name,
            study_uid=study_uid or gate_meta.get("StudyInstanceUID"),
            series_uid=gate_meta.get("SeriesInstanceUID"),
            models_executed=[],
            ood_gate_result=ood_header.to_dict(),
            triage_priority="REJECTED_OOD",
            numeric_guard_passed=True,
        )
        _ = persist_early_audit("REJECTED_OOD")
        print(f"[OOD GATE] REJECTED_OOD ({mod_name}): {ood_header.ood_reasons}")
        return {"run_dir": run_dir, "ood_gate_json": ood_gate_path, "audit_log_json": audit_log_path}

    # -------------------------------------------------------------------------
    # Stage 1: MONAI / DICOM Ingestion + HU-Aware OOD Gate
    # -------------------------------------------------------------------------
    t0 = time.perf_counter()
    study = load_and_preprocess_ct(
        input_path=primary_series_path,
        window_preset=eff_window,
        anonymize_dicom=anonymize_dicom,
        working_nifti_dir=run_dir,
    )
    ood_full = validate_study_input(
        module=mod_name,
        dicom_metadata=gate_meta,
        volume_hu=study.volume_hu,
        spacing_mm=study.spacing_mm,
    )
    ood_gate_path.write_text(json.dumps(ood_full.to_dict(), indent=2), encoding="utf-8")
    if not ood_full.passed:
        audit_logger.log_inference_run(
            run_id=run_id,
            module=mod_name,
            profile=profile_spec.name,
            study_uid=study_uid,
            series_uid=study.metadata.series_description,
            models_executed=[],
            ood_gate_result=ood_full.to_dict(),
            triage_priority="REJECTED_OOD",
            numeric_guard_passed=True,
        )
        persist_early_audit("REJECTED_OOD")
        print(f"[OOD GATE] REJECTED_OOD after HU verification ({mod_name}): {ood_full.ood_reasons}")
        return {"run_dir": run_dir, "ood_gate_json": ood_gate_path, "audit_log_json": audit_log_path}

    original_input_path = study.metadata.input_path
    native_volume_ref = None
    use_dual_res = bool(profile_spec.enable_dual_resolution and not disable_dual_res and native_cache_dir is not None)
    if study.volume_hu is not None and (use_dual_res or min(study.spacing_mm) < 1.0):
        try:
            tgt = (
                profile_spec.coarse_atlas_spacing_mm
                if use_dual_res
                else profile_spec.target_resample_spacing_mm
            )
            orig_spacing = study.spacing_mm
            rs_hu, rs_sp, rs_aff, native_volume_ref = prepare_dual_resolution_volume(
                volume_hu_xyz=study.volume_hu,
                orig_spacing_mm=orig_spacing,
                orig_affine=study.affine,
                cache_dir=native_cache_dir if native_cache_dir is not None else run_dir,
                coarse_spacing_mm=tgt,
                series_uid=str(gate_meta.get("SeriesInstanceUID") or stem or "primary"),
                contrast_phase=str(ood_full.detected_contrast_phase or "indeterminate"),
                nifti_path=original_input_path,
                enable_dual_res=use_dual_res,
            )
            study.volume_hu = rs_hu
            study.spacing_mm = rs_sp
            study.affine = rs_aff
            study.native_volume_ref = native_volume_ref
            del rs_hu
            w_p = CT_WINDOW_PRESETS[eff_window]
            study.volume_normalized = np.clip((study.volume_hu - w_p.min_hu) / max(w_p.max_hu - w_p.min_hu, 1.0), 0.0, 1.0).astype(np.float32)
        except Exception as exc:
            print(f"[WARN] Dual-resolution/canonical resampling skipped ({type(exc).__name__}: {exc}).")

    canonical_ref_nifti: Optional[Path] = None
    if study.volume_hu is not None:
        try:
            canonical_ref_nifti = write_canonical_reference_nifti(
                study.volume_hu,
                study.affine,
                run_dir / "reference_canonical.nii.gz",
            )
            study.metadata = replace(
                study.metadata,
                input_path=str(canonical_ref_nifti),
                input_format="nifti",
                preprocessed_shape=tuple(int(s) for s in study.volume_hu.shape),
                preprocessed_spacing_mm=tuple(float(s) for s in study.spacing_mm),
                affine=[[float(v) for v in row] for row in study.affine],
            )
        except Exception as exc:
            print(f"[WARN] Could not persist reference_canonical.nii.gz ({type(exc).__name__}: {exc}).")

    mem_trace: List[Dict[str, Any]] = [release_memory("after_dicom_load")]

    study_meta_dict = study.metadata.to_dict()
    study_meta_dict["original_input_path"] = original_input_path
    if canonical_ref_nifti is not None:
        study_meta_dict["canonical_reference_nifti"] = str(canonical_ref_nifti)
    study_meta_dict["profile"] = profile_spec.name
    study_meta_dict["module"] = mod_name
    study_meta_dict["detected_contrast_phase"] = ood_full.detected_contrast_phase or "indeterminate"
    study_meta_dict["dual_resolution"] = {
        "enabled": bool(use_dual_res and native_volume_ref is not None),
        "coarse_spacing_mm": list(study.spacing_mm),
        "native_volume_ref": native_volume_ref.to_dict() if native_volume_ref is not None else None,
        "native_cache_dir": str(native_cache_dir) if native_cache_dir is not None else None,
    }
    if anonymize_dicom:
        study_meta_dict = strip_phi_from_metadata_dict(study_meta_dict)

    vram_trace: List[Dict[str, Any]] = [_gpu_vram_snapshot("00_pipeline_start")]
    timings_sec: Dict[str, float] = {"ingest_and_ood_gate": round(time.perf_counter() - t0, 3)}
    models_provenance: List[Dict[str, str]] = []
    sandbox_calcs: List[Dict[str, Any]] = []

    organ_panel_path = run_dir / "organ_panel.json"
    stage1_path = run_dir / "stage1_anatomy.json"
    stage2_path = run_dir / "stage2_detections.json"
    stage3_path = run_dir / "stage3_segmentations.json"
    stage4_path = run_dir / "stage4_classifications.json"
    measurements_path = run_dir / "measurements.json"
    consensus_path = run_dir / "consensus.json"
    report_path = run_dir / "report.json"
    audit_log_path = run_dir / "audit_log.json"

    organ_panel: Dict[str, Any] = {}
    confirmed_pathology_findings: List[Dict[str, Any]] = []
    rejected_pathology_candidates: List[Dict[str, Any]] = []
    merlin_dict: Optional[Dict[str, Any]] = None
    pillar0_dict: Optional[Dict[str, Any]] = None
    nnunet_res_dict: Optional[Dict[str, Any]] = None
    stage1_out: Dict[str, Any] = {}
    stage3_payload: Dict[str, Any] = {}
    stage4_payload: Dict[str, Any] = {"classified_findings": []}
    phase_hu_volumes: Dict[str, Any] = {}
    organ_label_map_xyz: Optional[Any] = None
    primary_mask_xyz: Optional[Any] = None
    model2_mask_xyz: Optional[Any] = None
    top_pathology_mask_xyz: Optional[Any] = None
    multiphase_lesion_png: Optional[str] = None
    triage_priority: Optional[str] = None
    gate_uta_flags = derive_input_gate_unable_flags(ood_full, module=mod_name, spacing_mm=study.spacing_mm)
    unable_to_assess_all: List[Dict[str, Any]] = [f.to_dict() for f in gate_uta_flags]
    v4_candidates_payload: Dict[str, Any] = {"candidates": [], "unable_to_assess": list(unable_to_assess_all)}
    v4_verifications_path = run_dir / "v4_verifications.json"
    v4_verifications_payload: Optional[Dict[str, Any]] = None

    # =========================================================================
    # MODULE BRANCH A: MODULE 1 (`head_ich` — Non-Contrast Head CT Triage)
    # =========================================================================
    if mod_name == "head_ich":
        p0_adapter = Pillar0HeadCTAdapter(
            model_id=cfg.weights.pillar0_head_model_id,
            local_dir=cfg.weights.pillar0_head_local_dir,
        )
        with stage_resource_monitor("stage1_pillar0_head", audit_bucket=resource_telemetry):
            try:
                p0_pred = p0_adapter.predict_volume(study.volume_hu, clinical_indication=eff_indication)
                pillar0_dict = p0_pred.to_dict()
                models_provenance.append({
                    "name": p0_pred.model_name,
                    "version": p0_pred.model_id,
                    "weight_sha256": compute_model_checksum(cfg.weights.pillar0_head_local_dir),
                })
            finally:
                p0_adapter.unload()
                reclaim_stage_memory()
                release_cuda_memory()
                vram_trace.append(_gpu_vram_snapshot("01_pillar0_unloaded"))

        ich_nnunet = NNUNetV2TaskAdapter(
            task="head_ich",
            model_dir=cfg.weights.nnunet_models_dir / "head_ich",
        )
        with stage_resource_monitor("stage2_nnunet_head_ich", audit_bucket=resource_telemetry):
            try:
                ich_mask_xyz, ich_seg_res = ich_nnunet.segment(study.volume_hu, study.spacing_mm)
                nnunet_res_dict = ich_seg_res.to_dict()
                primary_mask_xyz = ich_mask_xyz
                if ich_mask_xyz is not None and ich_seg_res.detected:
                    save_mask_nifti(ich_mask_xyz, study.affine, run_dir / "mask_head_ich.nii.gz")
                models_provenance.append({
                    "name": ich_seg_res.model_name,
                    "version": ich_seg_res.status,
                    "weight_sha256": compute_model_checksum(cfg.weights.nnunet_models_dir / "head_ich"),
                })
            finally:
                ich_nnunet.unload()
                reclaim_stage_memory()
                release_cuda_memory()

        bp_measurement = compute_mask_measurements(
            binary_mask=primary_mask_xyz if primary_mask_xyz is not None else np.zeros(study.volume_hu.shape, dtype=np.uint8),
            spacing_mm=study.spacing_mm,
            prompt="intracranial hemorrhage",
            model_name=nnunet_res_dict["model_name"],
        )
        model2_result_dict = {"status": "SKIPPED_HEAD_ICH_MODULE", "model_name": "N/A", "measurement": None}
        triage_priority = compute_head_ich_triage_priority(
            pillar0_scores=(pillar0_dict or {}).get("phenotype_scores"),
            nnunet_metrics=bp_measurement.to_dict(),
            ood_passed=True,
        )

        if enable_sandbox_calcs and nnunet_res_dict.get("detected"):
            vol_cc = float(nnunet_res_dict.get("bleed_or_lesion_volume_cc") or 0.0)
            diam_mm = float(nnunet_res_dict.get("max_3d_diameter_mm") or 0.0)
            calc_out = run_sandboxed_calculation(
                "import math\nabc2_cc = round((diam_cm * (diam_cm * 0.75) * (diam_cm * 0.6)) / 2.0, 2)\n"
                "result = {'abc2_est_cc': abc2_cc, 'exact_3d_cc': round(exact_cc, 2)}",
                context_vars={"diam_cm": diam_mm / 10.0, "exact_cc": vol_cc},
            )
            sandbox_calcs.append({"formula": "ICH ABC/2 vs Exact 3D Volume", **calc_out})

        if nnunet_res_dict.get("detected"):
            ich_prob = float((pillar0_dict or {}).get("phenotype_scores", {}).get("ich_probability", 0) or 0.0)
            ich_verified = ich_prob >= 50.0
            confirmed_pathology_findings.append(
                {
                    "finding_id": "ich_01",
                    "finding_name": "acute intracranial hemorrhage candidate",
                    "prompt": "intracranial hemorrhage",
                    "anatomical_location": nnunet_res_dict.get("anatomical_compartment", "intracranial"),
                    "volume_cc": nnunet_res_dict.get("bleed_or_lesion_volume_cc"),
                    "max_3d_diameter_mm": nnunet_res_dict.get("max_3d_diameter_mm"),
                    "mean_hu": nnunet_res_dict.get("mean_hu"),
                    "lesion_count": nnunet_res_dict.get("component_count"),
                    "consensus_tier": "VERIFIED_FINDING" if ich_verified else "INDETERMINATE_NEEDS_REVIEW",
                    "verifier_status": "VERIFIED_FINDING" if ich_verified else "INDETERMINATE",
                    "calibrated_confidence": CalibrationAdapter.from_json_path(calibration_artifact).calibrate(
                        detector_name=str(nnunet_res_dict["model_name"]),
                        finding_category="intracranial_hemorrhage",
                        raw_score=(ich_prob / 100.0) if ich_prob > 0.0 else None,
                        is_deterministic_rule=(ich_prob <= 0.0),
                    ).to_dict(),
                    "supporting_models": [nnunet_res_dict["model_name"]],
                }
            )
        organ_panel = {"status": "HEAD_CT_NCCT", "detected_contrast_phase": "non_contrast", "triage_priority": triage_priority}
        organ_panel_path.write_text(json.dumps(organ_panel, indent=2), encoding="utf-8")
        mem_trace.append(release_memory("after_stage2_3_merlin_nnunet"))

    # =========================================================================
    # MODULE BRANCH B: MODULE 2 (`abdomen` — Commercial-Clean Abdominal Copilot)
    # =========================================================================
    else:
        canonical_shape = tuple(int(s) for s in study.volume_hu.shape)
        ts_adapter = TotalSegmentatorAdapter(
            task="total",
            fast=False,
            weights_dir=cfg.weights.totalsegmentator_weights_dir,
            nr_thr_resamp=1,
            nr_thr_saving=1,
        )
        ts_total_map: Optional[Any] = None
        if ts_adapter.is_installed() and route_cfg.get("totalsegmentator"):
            nii_in = canonical_ref_nifti if canonical_ref_nifti is not None else Path(study.metadata.input_path)
            if nii_in.is_file():
                with stage_resource_monitor("stage1_totalseg", audit_bucket=resource_telemetry):
                    try:
                        ts_total_map, ts_info = ts_adapter.segment_nifti(
                            nii_in,
                            run_dir / "mask_totalseg_total.nii.gz",
                            target_shape=canonical_shape,
                        )
                    finally:
                        ts_adapter.unload()
                        reclaim_stage_memory()
                models_provenance.append({
                    "name": "TotalSegmentator (Apache-2.0 total)",
                    "version": "total",
                    "weight_sha256": "pip_managed_apache2",
                })
        else:
            ts_adapter.unload()
        mem_trace.append(release_memory("after_totalsegmentator"))

        # v4.0 Sprint 2: Opt-in / auto-triggered TotalSegmentator `breasts` subtask on CAP/oncology
        ts_breasts_map: Optional[Any] = None
        run_breasts = should_enable_breasts_subtask(
            module=mod_name,
            region=eff_region,
            clinical_indication=eff_indication,
            enable_breasts_override=enable_breasts,
        )
        if run_breasts:
            nii_in_b = canonical_ref_nifti if canonical_ref_nifti is not None else Path(study.metadata.input_path)
            if nii_in_b.is_file():
                with stage_resource_monitor("stage1_breasts", audit_bucket=resource_telemetry):
                    try:
                        ts_breasts_map, b_info = segment_breasts_subtask(
                            input_nifti_path=nii_in_b,
                            output_path=run_dir / "mask_totalseg_breasts",
                            target_shape=canonical_shape,
                            existing_canonical_atlas=None,
                            weights_dir=cfg.weights.totalsegmentator_weights_dir,
                        )
                    finally:
                        reclaim_stage_memory()
                if b_info.get("unable_to_assess"):
                    unable_to_assess_all.append(b_info["unable_to_assess"])
                if b_info.get("status") == "COMPLETED":
                    models_provenance.append({
                        "name": "TotalSegmentator (breasts)",
                        "version": "breasts",
                        "weight_sha256": "pip_managed",
                    })
            mem_trace.append(release_memory("after_totalsegmentator_breasts"))

        model2_runner = NNUNetOrMonaiSegmenter(config=cfg)
        organ_label_map_xyz = None
        monai_map: Optional[Any] = None
        organ_id_map: Dict[int, str] = {}
        with stage_resource_monitor("stage1_monai_wholebody", audit_bucket=resource_telemetry):
            try:
                m2_mask_xyz, model2_result = model2_runner.segment_volume(
                    study=study, prompt=eff_prompt, output_mask_path=run_dir / "mask_monai.nii.gz"
                )
                monai_map, organ_id_map = model2_runner.get_last_organ_label_map()
                model2_mask_xyz = m2_mask_xyz
                models_provenance.append({
                    "name": "MONAI wholeBody_ct_segmentation",
                    "version": "v0.2.7",
                    "weight_sha256": compute_model_checksum(cfg.weights.weights_root / "monai_bundles" / "wholeBody_ct_segmentation"),
                })
            finally:
                model2_runner.unload_model()
                del model2_runner
                reclaim_stage_memory()
                release_cuda_memory()
                vram_trace.append(_gpu_vram_snapshot("01_anatomy_seg_unloaded"))

        # Safely merge TotalSegmentator total -> MONAI fallback -> breasts IDs 19/20 strictly on background
        organ_label_map_xyz = merge_canonical_organ_atlases(
            primary_atlas=ts_total_map,
            fallback_atlas=monai_map,
            breast_atlas=ts_breasts_map,
            target_shape=canonical_shape,
        )

        # Sequential lossless secondary-series registration BEFORE Stage 1 so calcifications use non-contrast HU
        if multiphase_summary and len(multiphase_summary.get("kept_series", [])) >= 2:
            phase_hu_volumes = load_and_coregister_secondary_series(
                kept_series=multiphase_summary["kept_series"],
                primary_series_path=primary_series_path,
                reference_volume_hu_xyz=study.volume_hu,
                reference_spacing_mm=study.spacing_mm,
                window_preset=eff_window,
                anonymize_dicom=anonymize_dicom,
            )

        stage1_out = run_stage1_anatomy(
            volume_hu=study.volume_hu,
            spacing_mm=study.spacing_mm,
            monai_label_map=organ_label_map_xyz,
            study_metadata=study_meta_dict,
            output_json_path=stage1_path,
            phase_hu_volumes=phase_hu_volumes or None,
        )
        if stage1_out.get("_fused_atlas") is not None:
            organ_label_map_xyz = stage1_out["_fused_atlas"]
        del ts_total_map, ts_breasts_map, monai_map
        mem_trace.append(release_memory("after_stage1_anatomy"))

        organ_panel = stage1_out.get("organ_panel") or {}
        resolved_phase = organ_panel.get("detected_contrast_phase", "indeterminate")
        study_meta_dict["detected_contrast_phase"] = resolved_phase
        # Wave 1.1: Remove stale header-only CONTRAST_PHASE_INCOMPATIBLE once HU phase confirms contrast
        unable_to_assess_all = reconcile_contrast_phase_unable_flags(unable_to_assess_all, resolved_phase)

        # Derive primary organ mask from the exact same aligned canonical atlas (single source of truth!)
        canon_key = eff_prompt.strip().lower().replace(" ", "_")
        name_to_canon_id = {v: k for k, v in DEFAULT_ORGAN_ID_TO_NAME.items()}
        target_oid = name_to_canon_id.get(canon_key)
        canonical_organ_mask = None
        if target_oid is not None and organ_label_map_xyz is not None:
            cand_m = (np.asarray(organ_label_map_xyz, dtype=np.int32) == int(target_oid)).astype(np.uint8)
            if int(cand_m.sum()) > 0:
                canonical_organ_mask = cand_m
        primary_mask_xyz = (
            canonical_organ_mask
            if canonical_organ_mask is not None
            else (model2_mask_xyz if model2_mask_xyz is not None else np.zeros(canonical_shape, dtype=np.uint8))
        )

        # Single source of truth for Model 1 & Model 2 measurements on canonical aligned grid
        bp_measurement = compute_mask_measurements(
            binary_mask=primary_mask_xyz,
            spacing_mm=study.spacing_mm,
            prompt=eff_prompt,
            model_name="TotalSegmentator / Canonical Organ Atlas",
        )
        model2_result_dict = model2_result.to_dict()
        if target_oid is not None and canon_key in (organ_panel.get("organs") or {}):
            organ_panel["organs"][canon_key]["volume_cc"] = round(float(bp_measurement.volume_cc), 4)
            organ_panel["organs"][canon_key]["max_3d_diameter_mm"] = round(float(bp_measurement.max_diameter_mm), 2)
        organ_panel_path.write_text(json.dumps(organ_panel, indent=2), encoding="utf-8")

        # Run Merlin (phenotype-only by default to avoid 28.5 GB report-gen download) BEFORE Stage 2/3/4
        use_merlin = route_cfg.get("merlin", True) if enable_merlin is None else bool(enable_merlin)
        if use_merlin:
            merlin_gen_rep = bool(enable_merlin_report_gen and profile_spec.name != "colab_t4")
            merlin_m = Merlin3DModel(generate_report=merlin_gen_rep)
            with stage_resource_monitor("stage2_merlin_3d", audit_bucket=resource_telemetry):
                try:
                    merlin_input = canonical_ref_nifti if canonical_ref_nifti is not None and canonical_ref_nifti.is_file() else study.volume_hu
                    m_pred = merlin_m.predict_volume(merlin_input, clinical_indication=eff_indication)
                    merlin_dict = m_pred.to_dict()
                    models_provenance.append({"name": m_pred.model_name, "version": m_pred.model_id, "weight_sha256": "merlin_hf_cached"})
                finally:
                    merlin_m.unload()
                    reclaim_stage_memory()
                    release_cuda_memory()

        # v4.1.1 Fix 4: Run Stage 2/3/4 pathology detection BEFORE unified v4_candidates & VLM verification
        stage2_payload = run_stage2_detection(
            volume_hu=study.volume_hu,
            organ_label_map=organ_label_map_xyz,
            spacing_mm=study.spacing_mm,
            organ_panel=organ_panel,
            phase_hu_volumes=phase_hu_volumes or None,
            region=eff_region,
            output_json_path=stage2_path,
        )
        stage3_payload = run_stage3_segmentation(
            volume_hu=study.volume_hu,
            organ_label_map=organ_label_map_xyz,
            spacing_mm=study.spacing_mm,
            stage2_candidates=stage2_payload.get("candidates", []),
            min_lesion_cc_override=min_lesion_cc,
            output_json_path=stage3_path,
            phase_hu_volumes=phase_hu_volumes or None,
        )
        confirmed_pathology_findings = list(stage3_payload.get("verified_lesions", []))
        rejected_pathology_candidates = list(stage3_payload.get("rejected_candidates", []))
        stage4_payload = run_stage4_classification(
            stage3_payload=stage3_payload,
            phase_hu_volumes=phase_hu_volumes or None,
            lesion_masks=stage3_payload.get("_verified_masks"),
            merlin_result=merlin_dict,
            organ_panel=organ_panel,
            output_json_path=stage4_path,
        )
        suppressed_names = {
            str(s.get("finding_name") or "").strip().lower()
            for s in (stage4_payload.get("suppressed_contrast_artifacts") or [])
            if isinstance(s, dict)
        }
        if suppressed_names:
            confirmed_pathology_findings = [
                p
                for p in confirmed_pathology_findings
                if str(p.get("prompt") or p.get("finding_name") or "").strip().lower() not in suppressed_names
            ]
        triage_priority = compute_abdomen_triage_priority(stage4_payload, organ_panel, module=mod_name)
        mem_trace.append(release_memory("after_stage2_3_merlin_nnunet"))

        # v4.0 Sprint 2 / v4.1.1: Sequential Unified Detector Queue (now includes Stage 3/4 lesions) -> v4_candidates.json
        det_names = (
            {d.strip().lower() for d in str(detectors).split(",") if d.strip()}
            if detectors
            else {"hu", "lung_nodule", "lymph_node", "coarse_ml_decoder"}
        )
        detector_objs: List[Any] = []
        if "lung_nodule" in det_names:
            lung_bundle_dir = cfg.weights.weights_root / "monai_bundles" / "lung_nodule_ct_detection"
            detector_objs.append(MonaiLungNodule3DDetector(bundle_dir=lung_bundle_dir))
        if "lymph_node" in det_names:
            detector_objs.append(LymphNode3DDetectorPlugin())
        if "coarse_ml_decoder" in det_names:
            ml_dec_ckpt = cfg.weights.weights_root / "coarse_ml_decoder" / "ml_decoder_head.pt"
            detector_objs.append(
                CoarseGlobalMultiLabelDetector(
                    checkpoint_path=ml_dec_ckpt,
                    calibration_adapter=cal_adapter,
                    operating_point=cal_adapter.operating_point,
                    audit_bucket=resource_telemetry,
                )
            )
        if "hu" in det_names:
            detector_objs.append(DeterministicHUCandidateDetector())
        pooled_coarse_feats: Optional[List[float]] = None
        if "coarse_ml_decoder" in det_names and study.volume_hu is not None:
            pooled_coarse_feats = extract_pooled_coarse_features(study.volume_hu, organ_label_map_xyz)
        with stage_resource_monitor("stage2_v4_detectors", audit_bucket=resource_telemetry):
            v4_candidates_payload = run_unified_detector_queue(
                detectors=detector_objs,
                native_ref=native_volume_ref,
                organ_label_map_coarse=organ_label_map_xyz,
                coarse_affine=study.affine.tolist() if hasattr(study.affine, "tolist") else study.affine,
                coarse_shape_xyz=canonical_shape,
                context={
                    "module": mod_name,
                    "series_uid": str(gate_meta.get("SeriesInstanceUID") or stem or "primary"),
                    "organ_panel": organ_panel,
                    "volume_hu_coarse": study.volume_hu,
                    "pooled_coarse_features": pooled_coarse_feats,
                    "coarse_spacing_mm": study.spacing_mm,
                    "stage4_findings": stage4_payload.get("classified_findings") or [],
                    "stage3_verified_lesions": confirmed_pathology_findings,
                },
                memory_release_cb=lambda tag: mem_trace.append(release_memory(tag)),
                output_json_path=run_dir / "v4_candidates.json",
            )
            reclaim_stage_memory()
        merged_uta = reconcile_contrast_phase_unable_flags(
            list(unable_to_assess_all) + list(v4_candidates_payload.get("unable_to_assess") or []),
            resolved_phase,
        )
        unable_to_assess_all = merged_uta
        v4_candidates_payload["unable_to_assess"] = merged_uta
        (run_dir / "v4_candidates.json").write_text(json.dumps(v4_candidates_payload, indent=2), encoding="utf-8")

    # Visual Slice Extraction (Standard Radiological R/L Orientation)
    key_slices = extract_informative_slices(
        volume_normalized=study.volume_normalized,
        output_dir=run_dir,
        focus_voxel_xyz=bp_measurement.centroid_voxel,
        organ_mask=primary_mask_xyz,
        pathology_mask=top_pathology_mask_xyz,
    )
    sampled_slices = sample_equidistant_volume_slices(
        volume_hu=study.volume_hu if study.volume_hu is not None else study.volume_normalized,
        output_dir=run_dir,
        max_slices=medgemma_slices,
        spacing_z_mm=study.spacing_mm[2],
    )
    finding_gallery_items, triphasic_info = generate_finding_visual_gallery(
        volume_hu=study.volume_hu if study.volume_hu is not None else study.volume_normalized,
        output_dir=run_dir,
        stage4_classifications=stage4_payload if isinstance(stage4_payload, dict) else None,
        verified_lesions=confirmed_pathology_findings,
        verified_masks=stage3_payload.get("_verified_masks") if isinstance(stage3_payload, dict) else None,
        organ_panel=organ_panel,
        phase_hu_volumes=phase_hu_volumes or None,
    )
    multiphase_lesion_caption: Optional[str] = None
    if isinstance(triphasic_info, dict) and triphasic_info.get("png_path"):
        multiphase_lesion_png = str(triphasic_info["png_path"])
        multiphase_lesion_caption = str(triphasic_info.get("caption") or "") or None
    measurements_payload: Dict[str, Any] = {
        "study_metadata": study_meta_dict,
        "measurement": bp_measurement.to_dict(),
        "model2_nnunet_baseline": model2_result_dict,
        "triage_priority": triage_priority,
        "key_slices": key_slices.to_dict(),
        "organ_panel_path": str(organ_panel_path),
        "finding_gallery_count": len(finding_gallery_items),
        "triphasic_comparison_png": multiphase_lesion_png,
    }
    measurements_path.write_text(json.dumps(measurements_payload, indent=2), encoding="utf-8")

    # Export DICOM-SEG before releasing heavy 3D masks
    exported_seg_path: Optional[Path] = None
    exported_seg_status = "SKIPPED"
    exported_seg_names: List[str] = []
    if export_dicom_seg or push_pacs or profile_spec.enable_pacs_push:
        seg_masks: Dict[str, Any] = {}
        if primary_mask_xyz is not None:
            seg_masks[eff_prompt] = primary_mask_xyz
        verified_lesion_masks = stage3_payload.get("_verified_masks") if isinstance(stage3_payload, dict) else None
        if isinstance(verified_lesion_masks, dict):
            for l_name, l_mask in verified_lesion_masks.items():
                if l_mask is not None:
                    seg_masks[str(l_name)] = l_mask
        if seg_masks:
            exported_seg_path, exported_seg_status, seg_meta = export_masks_to_dicom_seg(
                masks_xyz=seg_masks,
                source_dicom_dir=primary_series_path if primary_series_path.is_dir() else None,
                output_path=run_dir / "ai_segmentations.seg.dcm",
                study_metadata=study_meta_dict,
            )
            exported_seg_names = list((seg_meta or {}).get("segments_exported", seg_masks.keys()))

    # Build MedGemma 2 E4B wrapper & pre-extract 24 RGB PIL slices BEFORE freeing heavy 3D arrays
    chosen_mg_id = medgemma_model_id or profile_spec.medgemma_model_id
    chosen_soft_tokens = int(max_soft_tokens or profile_spec.medgemma_max_soft_tokens)
    mg2 = MedGemma2VLM(
        profile=profile_spec.name,
        model_id=chosen_mg_id,
        local_dir=cfg.weights.medgemma_local_dir,
        mode=route_cfg["medgemma2_mode"],
        enable_thinking=enable_thinking,
        max_soft_tokens=chosen_soft_tokens,
    )
    liver_org_info = (organ_panel.get("organs") or {}).get("liver") or {}
    liver_bbox = liver_org_info.get("bbox")
    liver_z_bounds = (
        (int(liver_bbox[4]), int(liver_bbox[5]))
        if isinstance(liver_bbox, (list, tuple)) and len(liver_bbox) >= 6
        else None
    )
    priority_z_set = {
        int(m["slice_index"])
        for m in (organ_panel.get("hepatic_mass_findings") or [])
        if isinstance(m, dict) and m.get("slice_index") is not None
    }
    for pf in confirmed_pathology_findings:
        if isinstance(pf, dict) and pf.get("slice_index") is not None:
            pname_l = str(pf.get("prompt") or pf.get("finding_name") or "").lower()
            ploc_l = str(pf.get("anatomical_subregion") or pf.get("anatomical_location") or "").lower()
            if "liver" in pname_l or "hepatic" in pname_l or "liver" in ploc_l or "hepatic" in ploc_l:
                priority_z_set.add(int(pf["slice_index"]))

    thorax_axilla_z_bounds = None
    if mod_name == "cap":
        orgs_dict = organ_panel.get("organs") or {}
        lung_z_mins, lung_z_maxs = [], []
        for lk in ("lung_right", "lung_left"):
            lb = (orgs_dict.get(lk) or {}).get("bbox")
            if isinstance(lb, (list, tuple)) and len(lb) >= 6:
                lung_z_mins.append(int(lb[4]))
                lung_z_maxs.append(int(lb[5]))
        if lung_z_mins and lung_z_maxs:
            lz0, lz1 = min(lung_z_mins), max(lung_z_maxs)
            # Upper 65% of lung Z-span covers breasts, chest wall, and bilateral axillae
            thorax_axilla_z_bounds = (int(round(lz0 + 0.35 * (lz1 - lz0))), lz1)
        elif study.volume_hu is not None and hasattr(study.volume_hu, "shape"):
            nz_full = int(study.volume_hu.shape[2])
            thorax_axilla_z_bounds = (int(round(0.68 * (nz_full - 1))), nz_full - 1)
        for pf in confirmed_pathology_findings:
            if isinstance(pf, dict) and pf.get("slice_index") is not None:
                priority_z_set.add(int(pf["slice_index"]))

    mg2_ctx: Dict[str, Any] = {
        "module": mod_name,
        "max_slices": medgemma_slices,
        "detected_contrast_phase": study_meta_dict.get("detected_contrast_phase"),
        "urinary_bladder_context": organ_panel.get("urinary_bladder_context") or {},
        "priority_z_indices": sorted(priority_z_set),
        "liver_z_bounds": liver_z_bounds,
        "thorax_axilla_z_bounds": thorax_axilla_z_bounds,
        "clinical_context_summary": clinical_context_payload.get("vlm_prompt_context") or "",
    }
    mg2_slice_pairs: Optional[List[Tuple[Any, str]]] = None
    v4_regional_packages: Optional[Dict[str, Dict[str, Any]]] = None
    use_v4_verifier = bool(mod_name in {"abdomen", "cap"} and not disable_vlm_verifier)
    if use_v4_verifier:
        default_rp = "thorax_breast_axilla,abdomen,pelvis_bones" if mod_name == "cap" else "abdomen"
        active_region_passes = [
            r.strip().lower()
            for r in str(region_passes or default_rp).split(",")
            if r.strip()
        ]
        ceiling_spec = load_vlm_ceiling_spec(profile=profile_spec.name, tokens_per_slice=chosen_soft_tokens)
        v4_cand_objs: List[CandidateFinding] = []
        for raw_c in (v4_candidates_payload.get("candidates") or []):
            if isinstance(raw_c, CandidateFinding):
                v4_cand_objs.append(raw_c)
            elif isinstance(raw_c, dict):
                try:
                    v4_cand_objs.append(CandidateFinding.from_dict(raw_c))
                except Exception:
                    continue
        v4_regional_packages = preextract_all_v4_regional_packages(
            candidates=v4_cand_objs,
            regions=active_region_passes,
            native_ref=native_volume_ref,
            coarse_volume_hu=study.volume_hu,
            organ_panel=organ_panel,
            ceiling_spec=ceiling_spec,
            max_candidates_override=max_candidates_per_region,
        )
    if study.volume_hu is not None and (not use_v4_verifier or mod_name != "cap"):
        mg2_slice_pairs = mg2.prepare_rgb_slice_pairs(study.volume_hu, context=mg2_ctx)

    # Free ALL heavy 3D arrays after biomarkers/deltas/slices/DICOM-SEG/RGB slabs are extracted, BEFORE loading MedGemma 2 E4B
    study.volume_hu = None
    study.volume_normalized = None
    phase_hu_volumes.clear()
    organ_label_map_xyz = None
    primary_mask_xyz = None
    model2_mask_xyz = None
    top_pathology_mask_xyz = None
    if isinstance(stage1_out, dict):
        stage1_out.pop("_fused_atlas", None)
    if isinstance(stage3_payload, dict):
        stage3_payload.pop("_verified_masks", None)
    mem_trace.append(release_memory("before_medgemma2_load"))

    # -------------------------------------------------------------------------
    # Stage 4/5: MedGemma 2 E4B (4-bit NF4 T4 / BF16 24GB) + Regional Verifier
    # -------------------------------------------------------------------------
    with stage_resource_monitor("stage4_medgemma2_verifier", audit_bucket=resource_telemetry):
        try:
            if use_v4_verifier and v4_regional_packages is not None:
                v4_verifications_payload = mg2.run_regional_verification_passes(
                    regional_packages=v4_regional_packages,
                    unable_to_assess=v4_candidates_payload.get("unable_to_assess") or [],
                    clinical_indication=eff_indication,
                    anatomical_context=mg2_ctx,
                    memory_release_cb=lambda tag: mem_trace.append(release_memory(tag)),
                )
                v4_verifications_path.write_text(json.dumps(v4_verifications_payload, indent=2), encoding="utf-8")

            if (
                mod_name == "cap"
                and isinstance(v4_verifications_payload, dict)
                and v4_verifications_payload.get("status") == "COMPLETED"
            ):
                synth_narr = str(v4_verifications_payload.get("synthesized_regional_narrative") or "").strip()
                mg2_pred = VLMVolumePrediction(
                    model_name="MedGemma 2 E4B Regional Verifier",
                    model_id=mg2.active_source,
                    status="COMPLETED",
                    findings=[ln.strip("-* ").strip() for ln in synth_narr.splitlines() if ln.strip()][:12],
                    narrative_report=synth_narr or "No unquarantined positive candidates visually verified; see structured metrics and quarantined notes.",
                    peak_vram_mb=v4_verifications_payload.get("peak_vram_mb"),
                )
            else:
                mg2_pred = mg2.predict_volume(
                    None,
                    clinical_indication=eff_indication,
                    context=mg2_ctx,
                    precomputed_slice_pairs=mg2_slice_pairs,
                )
            models_provenance.append({
                "name": mg2_pred.model_name,
                "version": mg2_pred.model_id,
                "weight_sha256": compute_model_checksum(cfg.weights.medgemma_local_dir),
            })
        finally:
            mg2.unload()
            del mg2_slice_pairs
            del v4_regional_packages
            reclaim_stage_memory()
            release_cuda_memory()
            mem_trace.append(release_memory("after_medgemma2_unload"))
            vram_trace.append(_gpu_vram_snapshot("05_medgemma2_unloaded"))

    blinded_visual_dict = {
        "prompt": eff_prompt,
        "target_visually_present": bool(bp_measurement.detected),
        "visual_summary": mg2_pred.narrative_report or "Automated VLM summary unavailable; relying on deterministic metrics.",
        "additional_visual_findings": [],
        "token_probability_pct": 85.0 if mg2_pred.status == "COMPLETED" else 0.0,
        "mean_token_logprob": -0.15 if mg2_pred.status == "COMPLETED" else 0.0,
        "raw_output": mg2_pred.narrative_report,
    }
    consensus_report = reconcile_three_model_consensus(
        prompt=eff_prompt,
        primary_measurement=bp_measurement.to_dict(),
        model2_result=model2_result_dict,
        medgemma_blinded=blinded_visual_dict,
        pathology_findings_sweep=confirmed_pathology_findings,
        rejected_pathology_candidates=rejected_pathology_candidates,
        organ_panel=organ_panel,
        pillar0_result=pillar0_dict,
        stage4_classifications=stage4_payload,
        multiphase_summary=multiphase_summary,
        v4_candidates=v4_candidates_payload.get("candidates"),
        v4_verifications=v4_verifications_payload,
        unable_to_assess=v4_candidates_payload.get("unable_to_assess"),
        calibration_adapter=cal_adapter,
    )
    save_consensus_json(consensus_report, consensus_path)
    consensus_dict = consensus_report.to_dict()

    # Wave 1.1: Canonical finding deduplication unifying v4 candidates, Stage 4, and pathology items
    ver_by_id = (v4_verifications_payload or {}).get("verifications_by_id") if isinstance(v4_verifications_payload, dict) else None
    dedup_bundle = deduplicate_canonical_findings(
        candidates=v4_candidates_payload.get("candidates") or [],
        stage4_findings=stage4_payload.get("classified_findings") or [],
        pathology_findings=confirmed_pathology_findings,
        verifications_by_id=ver_by_id,
    )
    canonical_unified_findings = dedup_bundle["canonical_findings"]
    # Sync verifier statuses back onto Stage 4 classified_findings so stage4_classifications.json stays consistent
    if isinstance(stage4_payload, dict) and isinstance(stage4_payload.get("classified_findings"), list) and ver_by_id:
        id_alias_map = dedup_bundle.get("id_alias_map") or {}
        canon_by_fid = {str(c.get("finding_id") or ""): c for c in canonical_unified_findings if isinstance(c, dict)}
        s4_updated = False
        for s4_item in stage4_payload["classified_findings"]:
            if not isinstance(s4_item, dict):
                continue
            s4_fid = str(s4_item.get("finding_id") or "")
            mapped_fid = str(id_alias_map.get(s4_fid) or s4_fid)
            c_match = canon_by_fid.get(mapped_fid)
            if c_match is not None and c_match.get("verifier_status"):
                s4_item["verifier_status"] = c_match["verifier_status"]
                if c_match.get("consensus_tier"):
                    s4_item["consensus_tier"] = c_match["consensus_tier"]
                s4_updated = True
        if s4_updated and stage4_path.is_file():
            stage4_path.write_text(json.dumps(stage4_payload, indent=2), encoding="utf-8")
    finding_gallery_items = reconcile_gallery_finding_ids(
        finding_gallery_items,
        canonical_unified_findings,
        id_alias_map=dedup_bundle.get("id_alias_map"),
    )

    # v4.1 Sprint 5: Persist clinical context & run longitudinal comparison when prior provided
    v4_ctx_path = run_dir / "v4_clinical_context.json"
    if fhir_json or lab_pdf or prior_report:
        v4_ctx_path.write_text(json.dumps(clinical_context_payload, indent=2), encoding="utf-8")

    from pipeline.schemas import FindingAttributeRecord as _FAR

    cur_study_date = str(gate_meta.get("StudyDate") or "").strip() or None
    prior_recs_typed = [
        _FAR.from_dict(r)
        for r in (clinical_context_payload.get("prior_report_findings") or [])
        if isinstance(r, dict)
    ]
    cur_recs_typed = [
        finding_dict_to_attribute_record(f, source="current_3d", study_date=cur_study_date)
        for f in canonical_unified_findings
        if isinstance(f, dict) and str(f.get("verifier_status") or "").strip().upper() != "LIKELY_ARTIFACT"
    ]
    v4_long_path = run_dir / "v4_longitudinal.json"
    if prior_dicom:
        longitudinal_payload = compare_longitudinal_dicom(
            current_records=cur_recs_typed,
            prior_records=prior_recs_typed,
            allow_affine_fallback=allow_affine_fallback,
            audit_bucket=resource_telemetry,
        )
        v4_long_path.write_text(json.dumps(longitudinal_payload, indent=2), encoding="utf-8")
    elif prior_recs_typed:
        longitudinal_payload = compare_longitudinal_report_only(
            current_records=cur_recs_typed,
            prior_records=prior_recs_typed,
        )
        v4_long_path.write_text(json.dumps(longitudinal_payload, indent=2), encoding="utf-8")

    extra_ctx_uta = list(clinical_context_payload.get("unable_to_assess") or []) + list(
        (longitudinal_payload or {}).get("unable_to_assess") or []
    )
    # Reconcile stale non-contrast flags against final resolved contrast phase before report assembly
    reconciled_final_uta = reconcile_contrast_phase_unable_flags(
        list(v4_candidates_payload.get("unable_to_assess") or unable_to_assess_all) + extra_ctx_uta,
        study_meta_dict.get("detected_contrast_phase"),
    )
    v4_candidates_payload["unable_to_assess"] = reconciled_final_uta

    # Construct Evidence Registry + RSNA report -> Evidence Gate -> External Numeric Guard
    active_series_uid = str(gate_meta.get("SeriesInstanceUID") or stem or "primary")
    evidence_registry = build_evidence_registry(
        series_uid=active_series_uid,
        v4_candidates=v4_candidates_payload.get("candidates"),
        v4_verifications=v4_verifications_payload,
        pathology_findings=canonical_unified_findings,
        stage4_classifications=stage4_payload,
        organ_panel=organ_panel,
        primary_measurement=bp_measurement.to_dict(),
        calibration_adapter=cal_adapter,
        longitudinal_comparison=longitudinal_payload or None,
    )
    rsna_systems = build_rsna_findings_by_system(
        organ_panel=organ_panel,
        pathology_findings=canonical_unified_findings,
        stage4_classifications=stage4_payload,
        primary_measurement=bp_measurement.to_dict(),
    )
    verified_impression = build_verified_impression(
        triage_priority=triage_priority,
        organ_panel=organ_panel,
        pathology_findings=canonical_unified_findings,
        stage4_classifications={"classified_findings": canonical_unified_findings} if canonical_unified_findings else stage4_payload,
        primary_measurement=bp_measurement.to_dict(),
    )
    structured_metrics = {
        "module": mod_name,
        "triage_priority": triage_priority,
        "primary_organ": bp_measurement.to_dict(),
        "nnunet_metrics": nnunet_res_dict or {},
        "pillar0_scores": (pillar0_dict or {}).get("phenotype_scores", {}),
        "pathology_findings": confirmed_pathology_findings,
        "stage4_classifications": stage4_payload.get("classified_findings", []),
        "v4_candidates": v4_candidates_payload.get("candidates", []),
        "organ_panel_organs": organ_panel.get("organs", {}),
        "diffuse_disease_flags": organ_panel.get("diffuse_disease_flags", []),
        "calcification_findings": organ_panel.get("calcification_findings", []),
        "cyst_findings": organ_panel.get("cyst_findings", []),
        "hepatic_mass_findings": organ_panel.get("hepatic_mass_findings", []),
        "longitudinal_deltas": (longitudinal_payload or {}).get("deltas", []),
        "sandbox_calcs": sandbox_calcs,
    }

    # v4.1 Sprint 6: Optional MedASR dictation strictly AFTER MedGemma 2 unload & reclaim_stage_memory()
    v4_dictation_path = run_dir / "v4_dictation.json"
    dictation_payload: Dict[str, Any] = {}
    if dictation_audio:
        from pipeline.asr import MedASRDictationAdapter

        medasr = MedASRDictationAdapter(local_dir=getattr(cfg.weights, "medasr_local_dir", None))
        dict_res = medasr.transcribe(
            audio_path=dictation_audio,
            structured_metrics=structured_metrics,
            audit_bucket=resource_telemetry,
            region="head" if mod_name == "head_ich" else "abdomen",
        )
        dictation_payload = dict_res.to_dict()
        v4_dictation_path.write_text(json.dumps(dictation_payload, indent=2), encoding="utf-8")
        if dict_res.unable_to_assess:
            v4_candidates_payload["unable_to_assess"] = list(
                v4_candidates_payload.get("unable_to_assess") or []
            ) + list(dict_res.unable_to_assess)

    # v4.1 Sprint 6: Optional auditable read-only orchestrator trace (external Numeric Guard follows)
    v4_orchestrator_trace_path = run_dir / "v4_orchestrator_trace.json"
    if orchestrator_inst is not None:
        orchestrator_inst.register_tool(
            "query_clinical_context",
            lambda: dict(clinical_context_payload),
        )
        orchestrator_trace_payload = orchestrator_inst.execute_plan(
            plan=[{"tool_name": "query_clinical_context", "args": {}}],
            trace_output_path=v4_orchestrator_trace_path,
        )

    raw_report = validate_structured_report_dict({
        "technique": f"3D CT ({mod_name}, phase={study_meta_dict.get('detected_contrast_phase')}, spacing={study.spacing_mm}).",
        "clinical_indication": eff_indication,
        "findings": mg2_pred.narrative_report or f"Segmented {eff_prompt}: {bp_measurement.volume_cc:.1f} cc ({bp_measurement.max_diameter_mm:.1f} mm).",
        "organ_measurements": normalize_organ_measurements(
            {eff_prompt: f"{bp_measurement.volume_cc:.1f} cc, max diameter {bp_measurement.max_diameter_mm:.1f} mm."}
        ),
        "findings_by_system": rsna_systems,
        "pathology_findings": (
            canonical_unified_findings
            or consensus_dict.get("pathology_finding_consensus")
            or confirmed_pathology_findings
        ),
        "differential_diagnoses": synthesize_differential_diagnoses(confirmed_pathology_findings, organ_panel=organ_panel),
        "impression": verified_impression,
        "discordance_alerts": [d.finding for d in consensus_report.discordant_or_contradicted_findings],
        "uncertainty_and_limitations": "AI decision-support draft; verify all measurements on source multiplanar CT slices.",
        "unable_to_assess": list(v4_candidates_payload.get("unable_to_assess") or []),
        "calibration_metadata": {
            "artifact_id": cal_adapter.artifact_id,
            "status": cal_adapter.status,
            "operating_point": cal_adapter.operating_point,
            "calibration_sample_n": cal_adapter.calibration_sample_n,
        },
        "clinical_context": clinical_context_payload,
        "longitudinal_comparison": longitudinal_payload,
        "dictation_addendum": dictation_payload,
    }).to_dict()

    # Step A: Deterministic Evidence Gate (Quarantine by default; Drop with --strict-evidence-gate)
    gated_report, evidence_gate_res = enforce_evidence_gate(
        report_dict=raw_report,
        registry=evidence_registry,
        strict_mode=strict_evidence_gate,
        regional_fallback_reviews=(v4_verifications_payload or {}).get("regional_fallback_reviews"),
    )

    # Step B: Final External Deterministic Numeric Guard
    guarded_report, numeric_guard_res = enforce_numeric_guard(
        report_dict=gated_report,
        structured_metrics=structured_metrics,
        module=mod_name,
        tolerance=0.2,
    )
    report_path.write_text(json.dumps(guarded_report, indent=2), encoding="utf-8")

    # Export HTML / PDF + optional DICOM-SEG / SR
    ng_badge_status = "PASSED" if bool(numeric_guard_res.get("numeric_guard_passed", True)) else "FLAGGED"
    audit_payload = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "pipeline_version": PIPELINE_VERSION,
        "module": mod_name,
        "profile": profile_spec.name,
        "orchestrator_trace_path": (
            str(v4_orchestrator_trace_path) if orchestrator_trace_payload is not None else None
        ),
        "dictation_status": dictation_payload.get("status") if dictation_payload else None,
        "runtime_efficiency": runtime_eff,
        "resource_telemetry": resource_telemetry,
        "operating_point": cal_adapter.operating_point,
        "triage_priority": triage_priority,
        "ood_gate_status": ood_full.status,
        "calibration_artifact_id": cal_adapter.artifact_id,
        "calibration_status": cal_adapter.status,
        "evidence_gate": gated_report.get("evidence_gate", {}),
        "numeric_guard": numeric_guard_res,
        "numeric_guard_status": ng_badge_status,
        "audit_status": ng_badge_status,
        "medgemma_blinded_visual_pass": blinded_visual_dict,
        "sandbox_calcs": sandbox_calcs,
        "models_executed": models_provenance,
        "gpu_vram_trace_mb": vram_trace,
        "memory_trace_gb": mem_trace,
        "thinking_trace": mg2_pred.thinking_trace,
        "v4_regional_verification": (
            {
                "status": v4_verifications_payload.get("status"),
                "region_summaries": v4_verifications_payload.get("region_summaries", {}),
                "fallback_review_count": len(v4_verifications_payload.get("regional_fallback_reviews") or []),
            }
            if isinstance(v4_verifications_payload, dict)
            else None
        ),
    }
    exported = export_draft_reports(
        output_dir=run_dir,
        report=guarded_report,
        measurements_payload=measurements_payload,
        consensus=consensus_dict,
        audit_log=audit_payload,
        key_slices_png=key_slices.key_slices_png,
        merlin_screening=merlin_dict,
        organ_panel=organ_panel,
        pathology_findings=guarded_report.get("pathology_findings"),
        stage4_classifications=stage4_payload,
        multiphase_summary=multiphase_summary,
        multiphase_lesion_png=multiphase_lesion_png,
        multiphase_lesion_caption=multiphase_lesion_caption,
        finding_gallery=finding_gallery_items,
    )
    audit_log_path.write_text(json.dumps(audit_payload, indent=2), encoding="utf-8")

    # Record immutable QMS audit trail
    audit_logger.log_inference_run(
        run_id=run_id,
        module=mod_name,
        profile=profile_spec.name,
        study_uid=study_uid or gate_meta.get("StudyInstanceUID"),
        series_uid=gate_meta.get("SeriesInstanceUID"),
        models_executed=models_provenance,
        ood_gate_result=ood_full.to_dict(),
        triage_priority=triage_priority,
        numeric_guard_passed=bool(numeric_guard_res.get("numeric_guard_passed", True)),
        numeric_guard_violations=numeric_guard_res.get("numeric_guard_violations"),
        sandbox_calcs_executed=sandbox_calcs,
    )

    if export_dicom_sr or push_pacs or profile_spec.enable_pacs_push:
        sr_path, sr_status, _ = export_report_to_dicom_sr(
            report=guarded_report,
            consensus=consensus_dict,
            study_metadata=study_meta_dict,
            output_path=run_dir / "ai_report.sr.dcm",
            source_dicom_dir=primary_series_path if primary_series_path.is_dir() else None,
            stage4_classifications=stage4_payload,
        )
        if push_pacs and pacs_client is not None and sr_path:
            push_clinical_exports_to_orthanc(
                pacs_client,
                DicomExportResult(
                    dicom_seg_path=exported_seg_path,
                    dicom_sr_path=sr_path,
                    seg_status=exported_seg_status,
                    sr_status=sr_status,
                    referenced_study_uid=study_uid,
                    referenced_series_uid=gate_meta.get("SeriesInstanceUID"),
                    segments_exported=exported_seg_names,
                ),
            )

    print(f"Pipeline v{PIPELINE_VERSION} complete ({mod_name} / {profile_spec.name}) | Priority: {triage_priority} | NumericGuard: {numeric_guard_res.get('enforcement_action')}")
    out_artifacts: Dict[str, Path] = {
        "run_dir": run_dir,
        "ood_gate_json": ood_gate_path,
        "report_json": report_path,
        "measurements_json": measurements_path,
        "consensus_json": consensus_path,
        "draft_report_html": Path(exported.html_path),
        "audit_log_json": audit_log_path,
    }
    if v4_verifications_path.is_file():
        out_artifacts["v4_verifications_json"] = v4_verifications_path
    if v4_ctx_path.is_file():
        out_artifacts["v4_clinical_context_json"] = v4_ctx_path
    if v4_long_path.is_file():
        out_artifacts["v4_longitudinal_json"] = v4_long_path
    if v4_orchestrator_trace_path.is_file():
        out_artifacts["v4_orchestrator_trace_json"] = v4_orchestrator_trace_path
    if v4_dictation_path.is_file():
        out_artifacts["v4_dictation_json"] = v4_dictation_path
    return out_artifacts


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run Commercial-Clean 3D CT Co-Pilot (v3.1).")
    parser.add_argument("--input", default=None, help="Path to 3D CT scan (.nii/.nii.gz, DICOM dir, or multi-series study dir).")
    parser.add_argument("--module", default="head_ich", choices=["head_ich", "abdomen", "cap"], help="Clinical target module (head_ich primary, abdomen secondary).")
    parser.add_argument("--profile", default="colab_t4", choices=sorted(COMPUTE_PROFILES.keys()), help="Hardware compute profile (colab_t4 | hospital_24gb).")
    parser.add_argument("--prompt", default=None, help="Optional primary anatomical target override.")
    parser.add_argument("--pathology-prompt", default=None, help="Optional comma-separated pathology targets.")
    parser.add_argument("--region", default=None, choices=sorted(REGION_PATHOLOGY_PANELS.keys()), help="Anatomical region override.")
    parser.add_argument("--multi-series", action="store_true", help="Enable multi-series triage and phase registration.")
    parser.add_argument("--medgemma-slices", type=int, default=24, help="Equidistant CT slices for MedGemma 2 E4B.")
    parser.add_argument("--max-soft-tokens", type=int, choices=[70, 140], default=None, help="MedGemma 2 soft vision tokens per slice.")
    parser.add_argument("--enable-thinking", action="store_true", help="Enable MedGemma 2 thinking channel trace.")
    parser.add_argument("--medgemma-model-id", default=None, help="Optional local path or HF ID (default google/medgemma-2-E4B-it).")
    parser.add_argument("--window", default=None, choices=sorted(CT_WINDOW_PRESETS.keys()))
    parser.add_argument("--indication", default=None, help="Clinical indication text.")
    parser.add_argument("--ground-truth-mask", default=None, help="Optional GT `.nii.gz` mask.")
    parser.add_argument("--output-dir", default=None, help="Optional explicit run output directory.")
    parser.add_argument("--enable-merlin", dest="enable_merlin", action="store_true", default=None)
    parser.add_argument("--disable-merlin", dest="enable_merlin", action="store_false")
    parser.add_argument("--enable-merlin-report-gen", action="store_true", default=False, help="Opt-in Merlin 28.5 GB RadiologyReport head (disabled by default and on colab_t4).")
    parser.add_argument("--enable-sandbox-calcs", dest="enable_sandbox_calcs", action="store_true", default=True)
    parser.add_argument("--no-sandbox-calcs", dest="enable_sandbox_calcs", action="store_false")
    parser.add_argument("--anonymize-dicom", action="store_true")
    parser.add_argument("--pacs-url", default=None)
    parser.add_argument("--study-uid", default=None)
    parser.add_argument("--pacs-user", default=None)
    parser.add_argument("--pacs-password", default=None)
    parser.add_argument("--push-pacs", action="store_true")
    parser.add_argument("--export-dicom-seg", action="store_true")
    parser.add_argument("--export-dicom-sr", action="store_true")
    parser.add_argument("--temp-dir", default=None, help="Local non-cloud-synced temp directory for native_cache/.")
    parser.add_argument("--keep-native-cache", action="store_true", help="Retain native_cache/ after run (hospital_24gb only; ignored on colab_t4).")
    parser.add_argument("--disable-dual-res", action="store_true", help="Disable native-resolution disk memmap caching.")
    parser.add_argument("--enable-breasts", dest="enable_breasts", action="store_true", default=None, help="Force-enable TotalSegmentator `breasts` subtask.")
    parser.add_argument("--disable-breasts", dest="enable_breasts", action="store_false", help="Force-disable TotalSegmentator `breasts` subtask.")
    parser.add_argument("--detectors", default=None, help="Comma-separated v4.0 detector queue (default: hu,lung_nodule,lymph_node,coarse_ml_decoder).")
    parser.add_argument("--region-passes", default=None, help="Comma-separated v4.0 VLM verification regions (default: thorax_breast_axilla,abdomen,pelvis_bones for cap; abdomen for abdomen).")
    parser.add_argument("--max-candidates-per-region", type=int, default=None, help="Optional override for per-region VLM candidate verification cap.")
    parser.add_argument("--disable-vlm-verifier", action="store_true", help="Disable Sprint 3 candidate-guided regional VLM verifier.")
    parser.add_argument("--strict-evidence-gate", action="store_true", help="Drop ungrounded/artifact-linked VLM sentences instead of quarantining to unverified_vlm_notes.")
    parser.add_argument("--calibration-artifact", default=None, help="Optional path to fitted calibration JSON artifact (default: config/calibration/v4_default.json).")
    parser.add_argument("--operating-point", default="balanced_youden", choices=list(VALID_OPERATING_POINTS), help="Active B2B calibration operating point.")
    parser.add_argument("--fhir-json", default=None, help="Optional FHIR R4 JSON clinical context bundle.")
    parser.add_argument("--lab-pdf", default=None, help="Optional lab report PDF/text file.")
    parser.add_argument("--prior-report", default=None, help="Optional prior radiology report text/PDF.")
    parser.add_argument("--prior-dicom", default=None, help="Optional prior 3D CT DICOM/NIfTI path for longitudinal comparison.")
    parser.add_argument("--allow-affine-fallback", action="store_true", help="Allow SimpleITK affine fallback when uniGradICON is unavailable.")
    parser.add_argument("--orchestrator", action="store_true", help="Enable staged read-only tool-calling clinical orchestrator.")
    parser.add_argument("--orchestrator-model", default=ORCHESTRATOR_MODEL_E4B, choices=list(ORCHESTRATOR_MODEL_CHOICES), help="Orchestrator model alias (opt-in larger MoE blocked on colab_t4).")
    parser.add_argument("--dictation-audio", default=None, help="Optional radiologist voice dictation audio clip (MedASR lazy addendum).")
    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    if not args.input and not (args.pacs_url and args.study_uid):
        parser.error("Either --input or both --pacs-url and --study-uid are required.")
    try:
        artifacts = run_end_to_end_pipeline(
            input_scan_path=args.input,
            prompt=args.prompt,
            pathology_prompt=args.pathology_prompt,
            window_preset=args.window,
            clinical_indication=args.indication,
            output_run_dir=args.output_dir,
            ground_truth_mask_path=args.ground_truth_mask,
            enable_merlin=args.enable_merlin,
            anonymize_dicom=args.anonymize_dicom,
            region=args.region,
            medgemma_slices=args.medgemma_slices,
            medgemma_model_id=args.medgemma_model_id,
            profile=args.profile,
            module=args.module,
            pacs_url=args.pacs_url,
            study_uid=args.study_uid,
            pacs_user=args.pacs_user,
            pacs_password=args.pacs_password,
            push_pacs=args.push_pacs,
            export_dicom_seg=args.export_dicom_seg,
            export_dicom_sr=args.export_dicom_sr,
            enable_thinking=args.enable_thinking,
            max_soft_tokens=args.max_soft_tokens,
            enable_sandbox_calcs=args.enable_sandbox_calcs,
            multi_series=args.multi_series,
            temp_dir=args.temp_dir,
            keep_native_cache=args.keep_native_cache,
            disable_dual_res=args.disable_dual_res,
            enable_breasts=args.enable_breasts,
            detectors=args.detectors,
            region_passes=args.region_passes,
            max_candidates_per_region=args.max_candidates_per_region,
            disable_vlm_verifier=args.disable_vlm_verifier,
            strict_evidence_gate=args.strict_evidence_gate,
            calibration_artifact=args.calibration_artifact,
            operating_point=args.operating_point,
            fhir_json=args.fhir_json,
            lab_pdf=args.lab_pdf,
            prior_report=args.prior_report,
            prior_dicom=args.prior_dicom,
            allow_affine_fallback=args.allow_affine_fallback,
            enable_orchestrator=args.orchestrator,
            orchestrator_model=args.orchestrator_model,
            dictation_audio=args.dictation_audio,
            enable_merlin_report_gen=args.enable_merlin_report_gen,
        )
    except Exception as exc:
        print(f"[ERROR] End-to-end pipeline failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        print(traceback.format_exc(), file=sys.stderr)
        return 1
    for name, path in artifacts.items():
        print(f"  {name:<24} -> {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
