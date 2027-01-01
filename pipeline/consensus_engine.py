"""
Stage 4 — Deterministic Multi-Model Consensus & Discordance Reconciliation Engine.

Compares independent outputs from:
  1. Model 1: **TotalSegmentator (Apache-2.0 `total`) / nnU-Net v2** (3D mask + foreground `mean_probability_pct`)
  2. Model 2: **MONAI Bundle / Secondary CT Baseline** (3D mask + real softmax `mean_probability_pct`, or `MODEL_2_NOT_TRAINED`)
  3. Model 3: **MedGemma 2 E4B (Mask-Blinded Visual Pass)** (independent visual detection + real token probability `%`)

Spatial & Quantitative Reconciliation:
  - Computes real 3D mask overlap (%) using MONAI `DiceMetric` (`compute_dice`) and
    physical volume agreement (%) between Model 1 and Model 2.
  - Partitions all observations into two strict, mutually exclusive lists saved in `consensus.json`:
      * `common_consensus_findings` (confirmed by all 3 models, or >=2 models with 3D spatial Dice >= 50.0% when both segmentation masks exist)
      * `discordant_or_contradicted_findings` (detected by only 1 model, spatially discordant with 3D Dice < 50.0%, or contradicted by the other two models — explicitly recording `observing_model`, `contradicting_models`, exact `probability_pct`, and `discordance_reason`)

Strict rule: Zero dummy agreement scores or fabricated probabilities.
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from pipeline.calibration import CalibrationAdapter
from pipeline.lesion_analysis import clean_location_phrase


SPATIAL_DICE_CONSENSUS_THRESHOLD_PCT = 50.0


@dataclass(frozen=True)
class ModelObservationSummary:
    """Per-model factual summary entering the consensus engine."""

    model_name: str
    available: bool
    status: str
    detected: Optional[bool]
    probability_pct: Optional[float]
    volume_cc: Optional[float] = None
    max_diameter_mm: Optional[float] = None
    notes: str = ""


@dataclass(frozen=True)
class InterModelAgreement:
    """Spatial and cross-modal agreement metrics across the 3 models."""

    spatial_dice_pct: Optional[float]
    volume_agreement_pct: Optional[float]
    mean_segmented_volume_cc: Optional[float]
    mean_max_diameter_mm: Optional[float]
    medgemma_visual_agrees_with_segmentation: Optional[bool]
    overall_agreement_state: str  # "SPATIAL_MASK_CONCORDANT", "NEGATIVE_CONCORDANT", or "DISCORDANT"


@dataclass(frozen=True)
class ConsensusFinding:
    """Observation confirmed across >=2 agreeing models (with spatial Dice >= 50% if dual-mask)."""

    finding: str
    detected: bool
    confirming_models: List[str]
    consensus_confidence_pct: float
    mean_volume_cc: Optional[float]
    mean_max_diameter_mm: Optional[float]
    inter_model_dice_pct: Optional[float]


@dataclass(frozen=True)
class DiscordantFinding:
    """Observation seen by only 1 model, spatially discordant, or contradicted by the others."""

    finding: str
    observing_model: str
    contradicting_models: List[str]
    probability_pct: float
    volume_cc: Optional[float]
    max_diameter_mm: Optional[float]
    discordance_reason: str


@dataclass(frozen=True)
class PathologyConsensusItem:
    """Confirmed or single-model flagged pathology/fluid finding across models + HU gate."""

    finding_name: str
    anatomical_location: str
    volume_cc: Optional[float]
    max_3d_diameter_mm: Optional[float]
    mean_hu: Optional[float]
    slice_index: Optional[int]
    consensus_tier: str  # "VERIFIED_FINDING", "INDETERMINATE_NEEDS_REVIEW", or "LIKELY_ARTIFACT_QUARANTINED"
    supporting_models: List[str]
    probability_pct: Optional[float] = None
    lesion_count: Optional[int] = None
    attenuation_characterization: Optional[str] = None
    normal_parenchyma_hu: Optional[float] = None
    hu_delta: Optional[float] = None
    largest_lesion: Optional[Dict[str, Any]] = None
    notes: str = ""
    finding_id: Optional[str] = None
    verifier_status: str = "INDETERMINATE"
    calibrated_confidence: Optional[Dict[str, Any]] = None


@dataclass(frozen=True)
class ConsensusReport:
    """Complete Stage 4 reconciliation payload persisted to `consensus.json`."""

    prompt: str
    active_models: List[str]
    model_summaries: List[ModelObservationSummary]
    inter_model_agreement: InterModelAgreement
    common_consensus_findings: List[ConsensusFinding]
    discordant_or_contradicted_findings: List[DiscordantFinding]
    pathology_assessment: Optional[Dict[str, Any]] = None
    merlin_3d_screening: Optional[Dict[str, Any]] = None
    anatomical_organ_consensus: Dict[str, Any] = field(default_factory=dict)
    pathology_finding_consensus: List[PathologyConsensusItem] = field(default_factory=list)
    diffuse_biomarker_flags: List[Dict[str, Any]] = field(default_factory=list)
    rejected_low_plausibility_candidates: List[Dict[str, Any]] = field(default_factory=list)
    suppressed_artifacts: List[Dict[str, Any]] = field(default_factory=list)
    unable_to_assess: List[Dict[str, Any]] = field(default_factory=list)
    calibration_artifact_id: str = "v4_default_uncalibrated"

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def compute_3d_spatial_dice_pct(mask_a: Any, mask_b: Any) -> float:
    """
    Compute exact 3D Sørensen–Dice overlap percentage (`[0.0, 100.0]`) between two binary
    masks using MONAI `DiceMetric` when PyTorch/MONAI are loaded, with exact mathematical
    equivalence for empty/binary arrays in lightweight unit-test environments.
    """
    try:
        import numpy as np
    except ImportError as exc:
        raise ImportError("numpy is required to compute 3D spatial Dice.") from exc

    a_bool = np.asarray(mask_a) > 0
    b_bool = np.asarray(mask_b) > 0
    if a_bool.shape != b_bool.shape:
        raise ValueError(
            f"Cannot compute 3D Dice between masks of different shapes: {a_bool.shape} vs {b_bool.shape}."
        )

    sum_a = int(a_bool.sum())
    sum_b = int(b_bool.sum())
    if sum_a == 0 and sum_b == 0:
        return 100.0
    if sum_a == 0 or sum_b == 0:
        return 0.0

    try:
        import torch
        from monai.metrics import DiceMetric

        dice_metric = DiceMetric(include_background=False, reduction="mean")
        t_a = torch.from_numpy(a_bool.astype(np.float32)[None, None, ...])
        t_b = torch.from_numpy(b_bool.astype(np.float32)[None, None, ...])
        dice_val = float(dice_metric(y_pred=t_a, y=t_b).item())
        return round(dice_val * 100.0, 2)
    except ImportError:
        intersection = int((a_bool & b_bool).sum())
        return round((2.0 * intersection / float(sum_a + sum_b)) * 100.0, 2)


def compute_volume_agreement_pct(vol_a_cc: float, vol_b_cc: float) -> float:
    """Compute physical volume agreement percentage `100 * (1 - |Va - Vb| / max(Va, Vb))`."""
    va = max(float(vol_a_cc), 0.0)
    vb = max(float(vol_b_cc), 0.0)
    if va == 0.0 and vb == 0.0:
        return 100.0
    denom = max(va, vb)
    if denom <= 0.0:
        return 0.0
    return round(max(0.0, (1.0 - abs(va - vb) / denom) * 100.0), 2)


def _finding_keywords(finding_name: str) -> Tuple[str, ...]:
    norm = finding_name.strip().lower()
    if "cyst" in norm:
        return ("cyst", "cystic", "hypodense")
    if "ascites" in norm:
        return ("ascites", "peritoneal fluid", "free fluid")
    if "pleural" in norm:
        return ("pleural effusion", "effusion", "pleural fluid")
    if "pericardial" in norm:
        return ("pericardial effusion", "pericardial fluid")
    if "pneumothorax" in norm:
        return ("pneumothorax",)
    if "nodule" in norm:
        return ("nodule", "pulmonary nodule", "lung nodule")
    if "gallstone" in norm or "stone" in norm or "calcul" in norm:
        return ("gallstone", "cholelithiasis", "stone", "calcul")
    if "hemorrhage" in norm:
        return ("hemorrhage", "bleed", "hematoma")
    if "tumor" in norm or "mass" in norm:
        return ("tumor", "mass", "lesion", "neoplasm", "carcinoma", "hypodense", "hyperdense")
    return tuple(w for w in norm.split() if len(w) > 2) or (norm,)


def _medgemma_pass_a_corroborates(finding_name: str, medgemma_blinded: Dict[str, Any]) -> bool:
    keywords = _finding_keywords(finding_name)
    text_blobs: List[str] = [str(medgemma_blinded.get("visual_summary", ""))]
    for item in medgemma_blinded.get("additional_visual_findings", []) or []:
        text_blobs.append(str(item))
    checklist = medgemma_blinded.get("screening_checklist") or {}
    if isinstance(checklist, dict):
        for cat in (
            "focal_masses_or_tumors",
            "cystic_or_hypodense_lesions",
            "fluid_collections",
            "diffuse_parenchymal_changes",
            "vascular_or_biliary_abnormalities",
            "lymphadenopathy_or_bone_lesions",
        ):
            val = checklist.get(cat)
            if isinstance(val, dict) and val.get("detected"):
                text_blobs.append(json.dumps(val))
            elif isinstance(val, list):
                for entry in val:
                    if isinstance(entry, dict) and entry.get("detected", True):
                        text_blobs.append(json.dumps(entry))
    combined = " ".join(text_blobs).lower()
    return any(kw in combined for kw in keywords)


def _parse_slice_numbers(slice_range: Any, fallback_indices: Any = None) -> List[int]:
    """Extract integer slice indices from strings like 'Z=0..22', 'slices 5-18', or lists."""
    nums: List[int] = []
    if isinstance(slice_range, int):
        nums.append(int(slice_range))
    elif isinstance(slice_range, (list, tuple)):
        for v in slice_range:
            if isinstance(v, (int, float)):
                nums.append(int(v))
            else:
                nums.extend(int(m) for m in re.findall(r"\d+", str(v)))
    elif isinstance(slice_range, str) and slice_range.strip():
        nums.extend(int(m) for m in re.findall(r"\d+", slice_range))
    if not nums and isinstance(fallback_indices, (list, tuple)):
        for v in fallback_indices:
            if isinstance(v, (int, float)):
                nums.append(int(v))
    return sorted(set(nums))


def is_pelvic_bladder_ascites_artifact(
    description: str,
    location_hint: str,
    slice_range: Any,
    suspicious_slices: Any,
    organ_panel: Optional[Dict[str, Any]],
    segmentation_ascites_confirmed: bool,
) -> Tuple[bool, str]:
    """
    Free-Fluid Cross-Verification Gate:
    Returns `(True, reason)` if a MedGemma ascites / peritoneal-fluid alert overlaps
    exclusively with the MONAI `urinary_bladder` Z-slice range while both quantitative
    `ascites` segmentation and the deterministic extravesical peritoneal fluid check are negative.
    """
    combined = f"{description} {location_hint}".lower()
    if not any(k in combined for k in ("ascites", "peritoneal fluid", "free fluid", "pelvic fluid")):
        return False, ""
    if segmentation_ascites_confirmed:
        return False, ""

    extra_fluid = (organ_panel or {}).get("extravesical_peritoneal_fluid") or {}
    if bool(extra_fluid.get("detected", False)):
        return False, ""

    bladder_ctx = (organ_panel or {}).get("urinary_bladder_context")
    if not isinstance(bladder_ctx, dict):
        return False, ""
    bz_min = bladder_ctx.get("bladder_z_min")
    bz_max = bladder_ctx.get("bladder_z_max")
    if bz_min is None or bz_max is None:
        return False, ""

    cited_slices = _parse_slice_numbers(slice_range, fallback_indices=suspicious_slices)
    lo = int(bz_min) - 2
    hi = int(bz_max) + 2
    if cited_slices and all(lo <= s <= hi for s in cited_slices):
        return (
            True,
            f"pelvic_bladder_overlap_unverified: MedGemma fluid alert slices {cited_slices} fall within "
            f"urinary bladder Z={bz_min}..{bz_max} ({bladder_ctx.get('volume_cc')} cc) with negative "
            "quantitative ascites and negative extravesical perihepatic/perisplenic fluid check.",
        )
    if not cited_slices and any(k in combined for k in ("pelvis", "pelvic", "bladder", "inferior")):
        return (
            True,
            f"pelvic_bladder_overlap_unverified: Pelvic fluid mention overlaps distended urinary bladder "
            f"(Z={bz_min}..{bz_max}, {bladder_ctx.get('volume_cc')} cc) with zero extravesical corroboration.",
        )
    return False, ""


def _merlin_corroborates(finding_name: str, merlin_screening: Optional[Dict[str, Any]]) -> bool:
    if not isinstance(merlin_screening, dict) or merlin_screening.get("status") != "COMPLETED":
        return False
    keywords = _finding_keywords(finding_name)
    for mf in merlin_screening.get("top_findings", []) or []:
        if isinstance(mf, dict) and float(mf.get("probability_pct", 0.0)) >= 50.0:
            lbl = str(mf.get("label", "")).lower()
            if any(kw in lbl for kw in keywords):
                return True
    return False


def reconcile_three_model_consensus(
    prompt: str,
    primary_measurement: Dict[str, Any],
    model2_result: Dict[str, Any],
    medgemma_blinded: Dict[str, Any],
    primary_mask: Optional[Any] = None,
    model2_mask: Optional[Any] = None,
    precomputed_spatial_dice_pct: Optional[float] = None,
    pathology_measurement: Optional[Dict[str, Any]] = None,
    merlin_screening: Optional[Dict[str, Any]] = None,
    pathology_findings_sweep: Optional[Sequence[Dict[str, Any]]] = None,
    rejected_pathology_candidates: Optional[Sequence[Dict[str, Any]]] = None,
    organ_panel: Optional[Dict[str, Any]] = None,
    pillar0_result: Optional[Dict[str, Any]] = None,
    stage4_classifications: Optional[Dict[str, Any]] = None,
    multiphase_summary: Optional[Dict[str, Any]] = None,
    v4_candidates: Optional[Sequence[Dict[str, Any]]] = None,
    v4_verifications: Optional[Dict[str, Any]] = None,
    unable_to_assess: Optional[Sequence[Dict[str, Any]]] = None,
    calibration_adapter: Optional[Any] = None,
) -> ConsensusReport:
    """
    Reconcile independent predictions from Model 1 (TotalSegmentator / nnU-Net v2), Model 2
    (MONAI Bundle baseline), and Model 3 (MedGemma 2 E4B Blinded Visual Pass) using v4.0
    per-finding calibrated confidence and verifier status (retiring pseudo-probabilistic tiers).
    """
    cal_adapter = calibration_adapter or CalibrationAdapter.from_json_path()
    ver_by_id = (v4_verifications or {}).get("verifications_by_id") if isinstance(v4_verifications, dict) else {}
    if not isinstance(ver_by_id, dict):
        ver_by_id = {}
    prompt_clean = prompt.strip()

    # --- Extract Model 1 (Primary Segmentation) ---
    m1_name = str(primary_measurement.get("model_name", "nnU-Net v2 / TotalSegmentator"))
    m1_det = bool(primary_measurement.get("detected", False))
    m1_prob = float(primary_measurement.get("mean_probability_pct") or 0.0)
    m1_vol = float(primary_measurement.get("volume_cc", 0.0))
    m1_diam = float(primary_measurement.get("max_diameter_mm", 0.0))

    m1_summary = ModelObservationSummary(
        model_name=m1_name,
        available=True,
        status="COMPLETED",
        detected=m1_det,
        probability_pct=round(m1_prob, 2),
        volume_cc=m1_vol,
        max_diameter_mm=m1_diam,
    )

    # --- Extract Model 2 (nnU-Net v2 / MONAI Bundle) ---
    m2_status = str(model2_result.get("status", "MODEL_2_NOT_TRAINED"))
    m2_meas = model2_result.get("measurement")
    m2_available = m2_status != "MODEL_2_NOT_TRAINED" and isinstance(m2_meas, dict)
    m2_name = str(model2_result.get("model_name", "nnU-Net v2"))

    if m2_available and isinstance(m2_meas, dict):
        m2_det: Optional[bool] = bool(m2_meas.get("detected", False))
        m2_prob: Optional[float] = round(float(m2_meas.get("mean_probability_pct") or 0.0), 2)
        m2_vol: Optional[float] = float(m2_meas.get("volume_cc", 0.0))
        m2_diam: Optional[float] = float(m2_meas.get("max_diameter_mm", 0.0))
    else:
        m2_det = None
        m2_prob = None
        m2_vol = None
        m2_diam = None

    m2_summary = ModelObservationSummary(
        model_name=m2_name,
        available=m2_available,
        status=m2_status,
        detected=m2_det,
        probability_pct=m2_prob,
        volume_cc=m2_vol,
        max_diameter_mm=m2_diam,
        notes=str(model2_result.get("status_reason", "")),
    )

    # --- Extract Model 3 (MedGemma 2 E4B Blinded Visual Pass) ---
    m3_name = "MedGemma 2 E4B (Blinded Visual)"
    m3_det = bool(medgemma_blinded.get("target_visually_present", False))
    m3_prob = round(float(medgemma_blinded.get("token_probability_pct") or 0.0), 2)
    m3_visual_note = str(medgemma_blinded.get("visual_summary", "")).strip()

    m3_summary = ModelObservationSummary(
        model_name=m3_name,
        available=True,
        status="COMPLETED_BLINDED_VISUAL",
        detected=m3_det,
        probability_pct=m3_prob,
        volume_cc=None,
        max_diameter_mm=None,
        notes=m3_visual_note,
    )

    active_models = [m1_name] + ([m2_name] if m2_available else []) + [m3_name]

    # --- Spatial Dice & Volume Agreement between Model 1 and Model 2 ---
    spatial_dice_pct: Optional[float] = precomputed_spatial_dice_pct
    if spatial_dice_pct is None and m2_available and primary_mask is not None and model2_mask is not None:
        spatial_dice_pct = compute_3d_spatial_dice_pct(primary_mask, model2_mask)

    vol_agree_pct: Optional[float] = None
    if m2_available and m2_vol is not None:
        vol_agree_pct = compute_volume_agreement_pct(m1_vol, m2_vol)

    # --- Partition Primary Target Observation into Consensus vs. Discordant ---
    common_findings: List[ConsensusFinding] = []
    discordant_findings: List[DiscordantFinding] = []

    positive_models: List[Tuple[str, float, Optional[float], Optional[float]]] = []
    negative_models: List[Tuple[str, float]] = []

    if m1_det:
        positive_models.append((m1_name, m1_prob, m1_vol, m1_diam))
    else:
        # Confidence in non-detection = complement of peak sub-threshold foreground probability
        negative_models.append((m1_name, round(max(0.0, 100.0 - m1_prob), 2)))

    if m2_available and m2_det is not None and m2_prob is not None:
        if m2_det:
            positive_models.append((m2_name, m2_prob, m2_vol, m2_diam))
        else:
            negative_models.append((m2_name, round(max(0.0, 100.0 - m2_prob), 2)))

    if m3_det:
        positive_models.append((m3_name, m3_prob, None, None))
    else:
        negative_models.append((m3_name, m3_prob))

    both_seg_positive = m1_det and bool(m2_available and m2_det)
    spatial_overlap_failed = (
        both_seg_positive
        and spatial_dice_pct is not None
        and spatial_dice_pct < SPATIAL_DICE_CONSENSUS_THRESHOLD_PCT
    )

    mean_seg_vol: Optional[float] = None
    mean_seg_diam: Optional[float] = None
    seg_vols = [v for _, _, v, _ in positive_models if v is not None]
    seg_diams = [d for _, _, _, d in positive_models if d is not None]
    if seg_vols:
        mean_seg_vol = round(sum(seg_vols) / len(seg_vols), 4)
    if seg_diams:
        mean_seg_diam = round(sum(seg_diams) / len(seg_diams), 4)

    if len(positive_models) >= 2 and not spatial_overlap_failed:
        confirming_names = [m[0] for m in positive_models]
        conf_pct = round(sum(m[1] for m in positive_models) / len(positive_models), 2)
        common_findings.append(
            ConsensusFinding(
                finding=(
                    f"Target '{prompt_clean}' positively identified across {len(confirming_names)} models"
                    + (f" (mean segmented volume {mean_seg_vol} cc)" if mean_seg_vol is not None else "")
                ),
                detected=True,
                confirming_models=confirming_names,
                consensus_confidence_pct=conf_pct,
                mean_volume_cc=mean_seg_vol,
                mean_max_diameter_mm=mean_seg_diam,
                inter_model_dice_pct=spatial_dice_pct,
            )
        )
        # If 2 models confirmed positive and 1 model missed/contradicted it, record the 1 negative dissent transparently
        if len(negative_models) == 1:
            neg_name, neg_conf = negative_models[0]
            discordant_findings.append(
                DiscordantFinding(
                    finding=f"Non-detection of '{prompt_clean}' by {neg_name}",
                    observing_model=neg_name,
                    contradicting_models=confirming_names,
                    probability_pct=neg_conf,
                    volume_cc=0.0,
                    max_diameter_mm=0.0,
                    discordance_reason=(
                        f"{neg_name} did not detect '{prompt_clean}', whereas {', '.join(confirming_names)} "
                        "independently confirmed its presence."
                    ),
                )
            )
        overall_state = (
            "SPATIAL_MASK_CONCORDANT"
            if len(confirming_names) >= 2
            else "DISCORDANT"
        )
        medgemma_agrees: Optional[bool] = m3_det is True

    elif spatial_overlap_failed:
        # Both segmentation models produced masks, but on non-overlapping regions (Dice < 50%)
        overall_state = "DISCORDANT"
        medgemma_agrees = False
        discordant_findings.append(
            DiscordantFinding(
                finding=f"Spatially discordant '{prompt_clean}' mask from {m1_name}",
                observing_model=m1_name,
                contradicting_models=[m2_name],
                probability_pct=round(m1_prob, 2),
                volume_cc=m1_vol,
                max_diameter_mm=m1_diam,
                discordance_reason=(
                    f"3D spatial Dice between {m1_name} ({m1_vol} cc) and {m2_name} ({m2_vol} cc) "
                    f"is {spatial_dice_pct}% (< {SPATIAL_DICE_CONSENSUS_THRESHOLD_PCT}% consensus threshold)."
                ),
            )
        )
        if m2_prob is not None:
            discordant_findings.append(
                DiscordantFinding(
                    finding=f"Spatially discordant '{prompt_clean}' mask from {m2_name}",
                    observing_model=m2_name,
                    contradicting_models=[m1_name],
                    probability_pct=m2_prob,
                    volume_cc=m2_vol,
                    max_diameter_mm=m2_diam,
                    discordance_reason=(
                        f"3D spatial Dice with {m1_name} is {spatial_dice_pct}% "
                        f"(< {SPATIAL_DICE_CONSENSUS_THRESHOLD_PCT}% consensus threshold)."
                    ),
                )
            )

    elif len(positive_models) == 1:
        # Classic single-model positive observation contradicted by the other active model(s)
        obs_name, obs_prob, obs_vol, obs_diam = positive_models[0]
        contra_names = [m[0] for m in negative_models]
        discordant_findings.append(
            DiscordantFinding(
                finding=f"Single-model '{prompt_clean}' detection by {obs_name}",
                observing_model=obs_name,
                contradicting_models=contra_names,
                probability_pct=round(obs_prob, 2),
                volume_cc=obs_vol,
                max_diameter_mm=obs_diam,
                discordance_reason=(
                    f"Observed only by {obs_name} (probability {obs_prob:.2f}%)"
                    + (f" at {obs_vol} cc" if obs_vol is not None else "")
                    + f"; not observed by {', '.join(contra_names)}."
                ),
            )
        )
        # Meanwhile, if >=2 models agreed on absence, record negative consensus too
        if len(negative_models) >= 2:
            neg_names = [m[0] for m in negative_models]
            neg_conf_mean = round(sum(m[1] for m in negative_models) / len(negative_models), 2)
            common_findings.append(
                ConsensusFinding(
                    finding=f"No '{prompt_clean}' detected by {len(neg_names)} of {len(active_models)} models",
                    detected=False,
                    confirming_models=neg_names,
                    consensus_confidence_pct=neg_conf_mean,
                    mean_volume_cc=0.0,
                    mean_max_diameter_mm=0.0,
                    inter_model_dice_pct=spatial_dice_pct,
                )
            )
            overall_state = "DISCORDANT"
        else:
            overall_state = "DISCORDANT"
        medgemma_agrees = (m3_det == (len(positive_models) >= 2))

    else:
        # Zero models detected the target -> full negative consensus
        neg_names = [m[0] for m in negative_models]
        neg_conf_mean = (
            round(sum(m[1] for m in negative_models) / len(negative_models), 2)
            if negative_models
            else 0.0
        )
        common_findings.append(
            ConsensusFinding(
                finding=f"Absence of '{prompt_clean}' confirmed across all {len(neg_names)} active models",
                detected=False,
                confirming_models=neg_names,
                consensus_confidence_pct=neg_conf_mean,
                mean_volume_cc=0.0,
                mean_max_diameter_mm=0.0,
                inter_model_dice_pct=spatial_dice_pct,
            )
        )
        overall_state = "NEGATIVE_CONCORDANT"
        medgemma_agrees = True

    suppressed_artifacts: List[Dict[str, Any]] = []
    confirmed_sweep: List[Dict[str, Any]] = [
        dict(p) for p in (pathology_findings_sweep or []) if isinstance(p, dict)
    ]
    rejected_sweep: List[Dict[str, Any]] = [
        dict(r) for r in (rejected_pathology_candidates or []) if isinstance(r, dict)
    ]
    bp_ascites_confirmed = any(
        "ascites" in str(p.get("prompt") or p.get("finding_name") or "").lower()
        for p in confirmed_sweep
    )
    checklist = medgemma_blinded.get("screening_checklist") or {}
    suspicious_slices_a = (
        checklist.get("suspicious_slice_indices", []) if isinstance(checklist, dict) else []
    )

    # --- Additional Single-Model Incidental Visual Observations from MedGemma Pass 3A ---
    extra_obs = medgemma_blinded.get("additional_visual_findings", [])
    if isinstance(extra_obs, list):
        unsegmented_contra = [m1_name] + ([m2_name] if m2_available else [])
        for item in extra_obs:
            text_obs = str(item.get("observation", "") if isinstance(item, dict) else item).strip()
            if not text_obs:
                continue
            suppress_bl, sup_reason = is_pelvic_bladder_ascites_artifact(
                description=text_obs,
                location_hint="",
                slice_range=None,
                suspicious_slices=suspicious_slices_a,
                organ_panel=organ_panel,
                segmentation_ascites_confirmed=bp_ascites_confirmed,
            )
            if suppress_bl:
                suppressed_artifacts.append(
                    {
                        "source": m3_name,
                        "raw_finding": text_obs,
                        "status": "pelvic_bladder_overlap_unverified",
                        "reason": sup_reason,
                    }
                )
                continue
            discordant_findings.append(
                DiscordantFinding(
                    finding=text_obs,
                    observing_model=m3_name,
                    contradicting_models=unsegmented_contra,
                    probability_pct=m3_prob,
                    volume_cc=None,
                    max_diameter_mm=None,
                    discordance_reason=(
                        f"Incidental visual observation reported solely by {m3_name} "
                        f"(sequence token confidence {m3_prob:.2f}%); not segmented/verified by "
                        f"{', '.join(unsegmented_contra)}."
                    ),
                )
            )

    # --- Separate Pathology Assessment & Multi-Pathology Consensus Verification ---
    pathology_summary: Optional[Dict[str, Any]] = None
    pathology_consensus_list: List[PathologyConsensusItem] = []

    if isinstance(pathology_measurement, dict):
        p_det = bool(pathology_measurement.get("detected", False))
        p_prob = float(pathology_measurement.get("mean_probability_pct") or 0.0)
        p_prompt = str(pathology_measurement.get("prompt", "pathology"))
        pathology_summary = {
            "prompt": p_prompt,
            "detected": p_det,
            "probability_pct": round(p_prob, 2),
            "volume_cc": pathology_measurement.get("volume_cc", 0.0),
            "max_diameter_mm": pathology_measurement.get("max_diameter_mm", 0.0),
            "source_model": pathology_measurement.get("model_name", "nnU-Net v2"),
            "note": (
                "Evaluated via nnU-Net v2 lesion segmentation; anatomical Model 2 "
                "(wholeBody_ct_segmentation) is excluded from lesion scoring because it is organ-only."
            ),
        }
        if p_det and not confirmed_sweep:
            confirmed_sweep.append(
                {
                    "prompt": p_prompt,
                    "anatomical_location": "target organ / CT region",
                    "volume_cc": pathology_measurement.get("volume_cc", 0.0),
                    "max_3d_diameter_mm": pathology_measurement.get("max_diameter_mm", 0.0),
                    "mean_hu": None,
                    "slice_index": (
                        int(round(pathology_measurement["centroid_voxel"][2]))
                        if pathology_measurement.get("centroid_voxel")
                        else None
                    ),
                    "mean_probability_pct": round(p_prob, 2),
                }
            )

    matched_sweep_names: List[str] = []
    det_cysts = list((organ_panel or {}).get("cyst_findings", []) or []) if isinstance(organ_panel, dict) else []
    det_calcs = list((organ_panel or {}).get("calcification_findings", []) or []) if isinstance(organ_panel, dict) else []

    for item in confirmed_sweep:
        f_name = str(item.get("prompt") or item.get("finding_name") or "pathology")
        matched_sweep_names.append(f_name.lower())
        prob_val = item.get("mean_probability_pct")
        prob_f = round(float(prob_val), 2) if prob_val is not None else None
        vol_cc_val = float(item.get("volume_cc", 0.0))
        diam_val = float(item.get("max_3d_diameter_mm", 0.0))
        mean_hu_val = item.get("mean_hu")
        loc_str = clean_location_phrase(str(item.get("anatomical_location", "unspecified CT region")))
        slice_idx = item.get("slice_index")
        lesion_cnt = item.get("lesion_count")
        atten_char = item.get("attenuation_characterization")
        norm_par_hu = item.get("normal_parenchyma_hu")
        hu_delta = item.get("hu_delta")
        largest_les = item.get("largest_lesion")

        models: List[str] = ["nnU-Net v2 / HU Gate", "HU Density Plausibility Gate"]
        if _medgemma_pass_a_corroborates(f_name, medgemma_blinded):
            models.append(m3_name)
        if _merlin_corroborates(f_name, merlin_screening):
            models.append("Stanford Merlin (3D Whole-Volume)")
        if isinstance(pillar0_result, dict) and pillar0_result.get("status") == "COMPLETED":
            p0_txt = " ".join(str(x).lower() for x in (pillar0_result.get("findings") or []))
            if any(kw in p0_txt for kw in _finding_keywords(f_name)):
                models.append("YalaLab Pillar0-HeadCT")
        if isinstance(stage4_classifications, dict):
            for clf in stage4_classifications.get("classified_findings", []) or []:
                if isinstance(clf, dict) and str(clf.get("finding_name", "")).lower() == f_name.lower():
                    for sm in clf.get("supporting_models", []) or []:
                        if sm not in models:
                            models.append(str(sm))
        if "cyst" in f_name.lower() and any(
            c.get("organ", "").split("_")[0] in f_name.lower() or c.get("organ", "").split("_")[0] in loc_str.lower()
            for c in det_cysts
        ):
            models.append("Deterministic HU Cyst Detector")
        if any(k in f_name.lower() for k in ("stone", "calcul", "calcif")) and any(
            c.get("organ", "").split("_")[0] in f_name.lower() or c.get("organ", "").split("_")[0] in loc_str.lower()
            for c in det_calcs
        ):
            models.append("Deterministic HU Calcification Detector")

        hu_txt = f"{float(mean_hu_val):.1f} HU" if mean_hu_val is not None else "HU N/A"
        cnt_txt = f"{lesion_cnt} discrete focus/foci, " if lesion_cnt else ""
        item_fid = str(item.get("finding_id") or f"pf_{len(pathology_consensus_list) + 1:02d}")
        v_rec = ver_by_id.get(item_fid) if isinstance(ver_by_id.get(item_fid), dict) else {}
        explicit_ver = str(v_rec.get("verifier_status") or item.get("verifier_status") or "").strip().upper()
        if explicit_ver == "LIKELY_ARTIFACT":
            suppressed_artifacts.append(
                {
                    "source": "MedGemma 2 E4B Candidate Verifier",
                    "finding_id": item_fid,
                    "raw_finding": f_name,
                    "status": "LIKELY_ARTIFACT",
                    "reason": str(v_rec.get("artifact_subtype") or v_rec.get("clinical_description") or "marked_likely_artifact"),
                }
            )
            continue
        if explicit_ver == "VERIFIED_FINDING" or len(models) >= 3:
            ver_status = "VERIFIED_FINDING"
            tier = "VERIFIED_FINDING"
            note_txt = f"Verified finding ({cnt_txt}total {vol_cc_val:.1f} cc, largest {diam_val:.1f} mm, {hu_txt})."
        else:
            ver_status = explicit_ver if explicit_ver in {"INDETERMINATE", "SKIPPED"} else "INDETERMINATE"
            tier = "INDETERMINATE_NEEDS_REVIEW"
            note_txt = (
                f"Indeterminate candidate requiring radiologist review ({cnt_txt}total {vol_cc_val:.1f} cc, "
                f"largest {diam_val:.1f} mm, {hu_txt})."
            )
            discordant_findings.append(
                DiscordantFinding(
                    finding=f"Indeterminate candidate '{f_name}' ({vol_cc_val:.1f} cc, largest {diam_val:.1f} mm, {hu_txt})",
                    observing_model="Segmentation / HU Candidate Sweep",
                    contradicting_models=["Not visually verified by MedGemma 2 verifier"],
                    probability_pct=prob_f or 0.0,
                    volume_cc=vol_cc_val,
                    max_diameter_mm=diam_val,
                    discordance_reason=note_txt,
                )
            )
        raw_sc_item = (prob_f / 100.0) if prob_f is not None else v_rec.get("verifier_raw_score")
        cal_dict_item = (
            item.get("calibrated_confidence")
            if isinstance(item.get("calibrated_confidence"), dict)
            else cal_adapter.calibrate(
                detector_name=models[0],
                finding_category=f_name,
                raw_score=raw_sc_item,
                is_deterministic_rule=(raw_sc_item is None),
            ).to_dict()
        )

        pathology_consensus_list.append(
            PathologyConsensusItem(
                finding_name=f_name,
                anatomical_location=loc_str,
                volume_cc=vol_cc_val,
                max_3d_diameter_mm=diam_val,
                mean_hu=mean_hu_val,
                slice_index=slice_idx,
                consensus_tier=tier,
                supporting_models=models,
                probability_pct=prob_f,
                lesion_count=lesion_cnt,
                attenuation_characterization=atten_char,
                normal_parenchyma_hu=norm_par_hu,
                hu_delta=hu_delta,
                largest_lesion=largest_les,
                notes=note_txt,
                finding_id=item_fid,
                verifier_status=ver_status,
                calibrated_confidence=cal_dict_item,
            )
        )

    # Incorporate deterministic HU cyst & calcification findings missed by sweep
    for cyst_idx, cyst in enumerate(det_cysts, start=1):
        c_name = str(cyst.get("finding_name", "simple cyst"))
        org_key = str(cyst.get("organ", "")).split("_")[0]
        if any("cyst" in m and org_key in m for m in matched_sweep_names):
            continue
        c_models = ["Deterministic HU Cyst Detector"]
        if _medgemma_pass_a_corroborates(c_name, medgemma_blinded):
            c_models.append(m3_name)
        c_ver = "VERIFIED_FINDING" if len(c_models) >= 2 else "INDETERMINATE"
        c_tier = "VERIFIED_FINDING" if c_ver == "VERIFIED_FINDING" else "INDETERMINATE_NEEDS_REVIEW"
        c_cal = cal_adapter.calibrate("det_hu_cyst", c_name, None, is_deterministic_rule=True).to_dict()
        pathology_consensus_list.append(
            PathologyConsensusItem(
                finding_name=c_name,
                anatomical_location=clean_location_phrase(cyst.get("anatomical_location")),
                volume_cc=cyst.get("volume_cc"),
                max_3d_diameter_mm=cyst.get("max_3d_diameter_mm"),
                mean_hu=cyst.get("mean_hu"),
                slice_index=cyst.get("slice_index"),
                consensus_tier=c_tier,
                supporting_models=c_models,
                lesion_count=1,
                attenuation_characterization="hypodense / cystic-range",
                normal_parenchyma_hu=cyst.get("normal_parenchyma_hu"),
                hu_delta=cyst.get("hu_delta"),
                notes=str(cyst.get("detail", "")),
                finding_id=str(cyst.get("finding_id") or f"det_cyst_{cyst_idx:02d}"),
                verifier_status=c_ver,
                calibrated_confidence=c_cal,
            )
        )

    for calc_idx, calc in enumerate(det_calcs, start=1):
        c_name = str(calc.get("finding_name", "calcification"))
        c_models = ["Deterministic HU Calcification Detector"]
        if _medgemma_pass_a_corroborates(c_name, medgemma_blinded):
            c_models.append(m3_name)
        c_ver = "VERIFIED_FINDING" if len(c_models) >= 2 else "INDETERMINATE"
        c_tier = "VERIFIED_FINDING" if c_ver == "VERIFIED_FINDING" else "INDETERMINATE_NEEDS_REVIEW"
        c_cal = cal_adapter.calibrate("det_hu_calcification", c_name, None, is_deterministic_rule=True).to_dict()
        pathology_consensus_list.append(
            PathologyConsensusItem(
                finding_name=c_name,
                anatomical_location=clean_location_phrase(calc.get("anatomical_location")),
                volume_cc=round(float(calc.get("total_volume_mm3", 0.0)) / 1000.0, 4),
                max_3d_diameter_mm=None,
                mean_hu=calc.get("peak_hu"),
                slice_index=calc.get("slice_index"),
                consensus_tier=c_tier,
                supporting_models=c_models,
                lesion_count=calc.get("count"),
                attenuation_characterization="hyperdense / calcified",
                notes=str(calc.get("detail", "")),
                finding_id=str(calc.get("finding_id") or f"det_calc_{calc_idx:02d}"),
                verifier_status=c_ver,
                calibrated_confidence=c_cal,
            )
        )

    # Merge v4.0 native-resolution detector candidates paired with Sprint 3 verifier verdicts
    seen_fids = {str(p.finding_id) for p in pathology_consensus_list if p.finding_id}
    for raw_c in v4_candidates or ():
        cd = raw_c.to_dict() if hasattr(raw_c, "to_dict") else (dict(raw_c) if isinstance(raw_c, dict) else {})
        if not cd:
            continue
        cfid = str(cd.get("finding_id") or "")
        if not cfid or cfid in seen_fids:
            continue
        v_rec = ver_by_id.get(cfid) if isinstance(ver_by_id.get(cfid), dict) else {}
        c_ver = str(v_rec.get("verifier_status") or "INDETERMINATE").strip().upper()
        if c_ver == "LIKELY_ARTIFACT":
            suppressed_artifacts.append(
                {
                    "source": "MedGemma 2 E4B Candidate Verifier",
                    "finding_id": cfid,
                    "raw_finding": str(cd.get("finding_type") or "candidate"),
                    "status": "LIKELY_ARTIFACT",
                    "reason": str(v_rec.get("artifact_subtype") or v_rec.get("clinical_description") or "marked_likely_artifact"),
                }
            )
            continue
        src_det = str(cd.get("source_detector") or "v4_detector")
        ftype = str(cd.get("finding_type") or "candidate")
        c_cal = (
            cd.get("calibrated_confidence")
            if isinstance(cd.get("calibrated_confidence"), dict)
            else cal_adapter.calibrate(
                detector_name=src_det,
                finding_category=ftype,
                raw_score=cd.get("raw_score") if cd.get("raw_score") is not None else v_rec.get("verifier_raw_score"),
                is_deterministic_rule=("det_hu" in src_det.lower() and cd.get("raw_score") is None),
            ).to_dict()
        )
        seen_fids.add(cfid)
        pathology_consensus_list.append(
            PathologyConsensusItem(
                finding_name=ftype.replace("_", " "),
                anatomical_location=clean_location_phrase(cd.get("anatomical_location")),
                volume_cc=cd.get("volume_cc"),
                max_3d_diameter_mm=cd.get("max_3d_diameter_mm"),
                mean_hu=cd.get("mean_hu"),
                slice_index=cd.get("peak_z_native") if cd.get("peak_z_native") is not None else cd.get("peak_z_coarse"),
                consensus_tier="VERIFIED_FINDING" if c_ver == "VERIFIED_FINDING" else "INDETERMINATE_NEEDS_REVIEW",
                supporting_models=[src_det] + (["MedGemma 2 E4B Verifier"] if c_ver == "VERIFIED_FINDING" else []),
                probability_pct=(round(float(cd["raw_score"]) * 100.0, 2) if cd.get("raw_score") is not None else None),
                lesion_count=1,
                notes=str(v_rec.get("clinical_description") or ""),
                finding_id=cfid,
                verifier_status=c_ver if c_ver in {"VERIFIED_FINDING", "INDETERMINATE", "SKIPPED"} else "INDETERMINATE",
                calibrated_confidence=c_cal,
            )
        )

    # Surface MedGemma Pass A 3D screening alerts not segmented by sweep (gated against pelvic bladder ascites!)
    if isinstance(checklist, dict):
        for cat in (
            "focal_masses_or_tumors",
            "cystic_or_hypodense_lesions",
            "fluid_collections",
            "vascular_or_biliary_abnormalities",
            "lymphadenopathy_or_bone_lesions",
        ):
            entry = checklist.get(cat)
            entries = entry if isinstance(entry, list) else ([entry] if isinstance(entry, dict) else [])
            for sub in entries:
                if not isinstance(sub, dict) or not sub.get("detected"):
                    continue
                desc = str(sub.get("description") or sub.get("organ_or_location") or cat.replace("_", " ")).strip()
                loc_hint = str(sub.get("organ_or_location", "see slice range")).strip()
                if cat == "fluid_collections" or any(k in desc.lower() for k in ("ascites", "peritoneal fluid", "free fluid")):
                    suppress_bl, sup_reason = is_pelvic_bladder_ascites_artifact(
                        description=desc,
                        location_hint=loc_hint,
                        slice_range=sub.get("slice_range"),
                        suspicious_slices=suspicious_slices_a,
                        organ_panel=organ_panel,
                        segmentation_ascites_confirmed=bp_ascites_confirmed,
                    )
                    if suppress_bl:
                        suppressed_artifacts.append(
                            {
                                "source": "MedGemma 2 E4B (Blinded Screen)",
                                "category": cat,
                                "raw_finding": desc,
                                "slice_range": sub.get("slice_range"),
                                "status": "pelvic_bladder_overlap_unverified",
                                "reason": sup_reason,
                            }
                        )
                        continue
                if any(any(kw in m_name for kw in _finding_keywords(desc)) for m_name in matched_sweep_names):
                    continue
                discordant_findings.append(
                    DiscordantFinding(
                        finding=f"MedGemma 3D screen ({cat}): {desc}",
                        observing_model="MedGemma 2 E4B (Blinded Screen)",
                        contradicting_models=["Not segmented by 3D lesion detector"],
                        probability_pct=m3_prob,
                        volume_cc=None,
                        max_diameter_mm=None,
                        discordance_reason=(
                            f"Visual screen alert ({cat}: {desc}; no 3D mask quantified); "
                            "verify directly on CT multiplanar stack."
                        ),
                    )
                )
                pathology_consensus_list.append(
                    PathologyConsensusItem(
                        finding_name=desc,
                        anatomical_location=clean_location_phrase(loc_hint),
                        volume_cc=None,
                        max_3d_diameter_mm=None,
                        mean_hu=None,
                        slice_index=None,
                        consensus_tier="INDETERMINATE_NEEDS_REVIEW",
                        supporting_models=["MedGemma 2 E4B (Blinded Screen)"],
                        probability_pct=m3_prob,
                        notes=f"Visual screen alert; no 3D mask quantified (attenuation={sub.get('attenuation')}, slices={sub.get('slice_range')}).",
                        finding_id=f"mg_screen_{len(pathology_consensus_list) + 1:02d}",
                        verifier_status="INDETERMINATE",
                        calibrated_confidence=cal_adapter.calibrate(
                            detector_name="medgemma2_blinded_screen",
                            finding_category=cat,
                            raw_score=(m3_prob / 100.0) if m3_prob is not None else None,
                        ).to_dict(),
                    )
                )

    # Deduplicate discordant_findings cleanly while preserving insertion order
    dedup_discordant: List[DiscordantFinding] = []
    seen_disc_keys = set()
    for d_item in discordant_findings:
        key = " ".join(d_item.finding.lower().split())
        if key not in seen_disc_keys:
            seen_disc_keys.add(key)
            dedup_discordant.append(d_item)
    discordant_findings = dedup_discordant

    diffuse_flags: List[Dict[str, Any]] = []
    organ_count = 0
    if isinstance(organ_panel, dict):
        diffuse_flags = list(organ_panel.get("diffuse_disease_flags", []) or [])
        organ_count = int(organ_panel.get("organ_count") or len(organ_panel.get("organs", {})))

    # --- Optional Whole-Volume 3D Screening Signals (Stanford Merlin) ---
    merlin_summary: Optional[Dict[str, Any]] = None
    if isinstance(merlin_screening, dict):
        merlin_summary = dict(merlin_screening)
        if merlin_screening.get("status") == "COMPLETED":
            active_models.append(str(merlin_screening.get("model_name", "Stanford Merlin")))
            for mf in merlin_screening.get("top_findings", [])[:3]:
                if isinstance(mf, dict) and float(mf.get("probability_pct", 0.0)) >= 50.0:
                    discordant_findings.append(
                        DiscordantFinding(
                            finding=f"Merlin 3D whole-volume finding: {mf.get('label')}",
                            observing_model="Stanford Merlin (3D Whole-Volume)",
                            contradicting_models=["Out-of-plane / not segmented by 3D organ masks"],
                            probability_pct=float(mf.get("probability_pct", 0.0)),
                            volume_cc=None,
                            max_diameter_mm=None,
                            discordance_reason=(
                                "Detected on whole-volume 3D screening by Stanford Merlin; "
                                "verify on full PACS multiplanar stack."
                            ),
                        )
                    )

    if isinstance(pillar0_result, dict) and pillar0_result.get("status") == "COMPLETED":
        active_models.append(str(pillar0_result.get("model_name", "YalaLab Pillar0-HeadCT")))
    if isinstance(multiphase_summary, dict) and multiphase_summary.get("phases_present"):
        active_models.append(f"Multi-Phase CT Engine ({', '.join(multiphase_summary['phases_present'])})")

    agreement = InterModelAgreement(
        spatial_dice_pct=spatial_dice_pct,
        volume_agreement_pct=vol_agree_pct,
        mean_segmented_volume_cc=mean_seg_vol,
        mean_max_diameter_mm=mean_seg_diam,
        medgemma_visual_agrees_with_segmentation=medgemma_agrees,
        overall_agreement_state=overall_state,
    )

    anatomical_organ_consensus = {
        "primary_organ_prompt": prompt_clean,
        "overall_agreement_state": overall_state,
        "spatial_dice_pct": spatial_dice_pct,
        "volume_agreement_pct": vol_agree_pct,
        "mean_segmented_volume_cc": mean_seg_vol,
        "mean_max_diameter_mm": mean_seg_diam,
        "medgemma_visual_agrees_with_segmentation": medgemma_agrees,
        "quantified_organ_panel_count": organ_count,
    }

    return ConsensusReport(
        prompt=prompt_clean,
        active_models=active_models,
        model_summaries=[m1_summary, m2_summary, m3_summary],
        inter_model_agreement=agreement,
        common_consensus_findings=common_findings,
        discordant_or_contradicted_findings=discordant_findings,
        pathology_assessment=pathology_summary,
        merlin_3d_screening=merlin_summary,
        anatomical_organ_consensus=anatomical_organ_consensus,
        pathology_finding_consensus=pathology_consensus_list,
        diffuse_biomarker_flags=diffuse_flags,
        rejected_low_plausibility_candidates=rejected_sweep,
        suppressed_artifacts=suppressed_artifacts,
        unable_to_assess=[
            (u.to_dict() if hasattr(u, "to_dict") else dict(u))
            for u in (unable_to_assess or ())
        ],
        calibration_artifact_id=cal_adapter.artifact_id,
    )


def save_consensus_json(consensus: ConsensusReport, output_path: str | Path) -> Path:
    """Persist `ConsensusReport` cleanly as `consensus.json`."""
    dest = Path(output_path).expanduser().resolve()
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(consensus.to_dict(), indent=2), encoding="utf-8")
    return dest
