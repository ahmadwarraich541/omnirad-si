"""
Decoupled Stage 4 — Lesion Classification & Anatomical Attribution (`pipeline/stage4_classification.py`, v3.0).

Classifies each verified Stage 3 lesion independently from segmentation using:
  - Deterministic attenuation & morphological features (mean HU, HU delta vs. host
    parenchyma, sphericity / axis elongation ratio, calcification >= 130 HU)
  - True multi-phase enhancement curves (when multiple phases were co-registered)
  - Cross-model VLM corroboration (Merlin abdomen phenotypes, Pillar0-HeadCT triage,
    MedGemma 2 visual verification)

Assigns strict clinical categories (`simple_cyst`, `complex_cystic_lesion`,
`solid_hypodense_mass`, `hypervascular_mass`, `calcification_or_calculus`,
`pulmonary_nodule_or_consolidation`, `free_fluid`), `consensus_tier`, and ranked
`differential_considerations`. Emits `stage4_classifications.json`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from pipeline.calibration import CalibrationAdapter
from pipeline.lesion_analysis import clean_location_phrase
from pipeline.multi_series_engine import compute_multiphase_enhancement_curve


LESION_CATEGORIES = frozenset(
    {
        "simple_cyst",
        "complex_cystic_lesion",
        "focal_hepatic_mass_or_lesion",
        "solid_hypodense_mass",
        "hypervascular_mass",
        "calcification_or_calculus",
        "pulmonary_nodule_or_consolidation",
        "free_fluid",
    }
)


def _compute_sphericity_proxy(axis_dims_mm: Optional[Sequence[float]]) -> Optional[float]:
    if not axis_dims_mm or len(axis_dims_mm) < 3:
        return None
    vals = sorted(max(float(v), 0.1) for v in axis_dims_mm[:3])
    return round(vals[0] / vals[2], 3)


def _resolve_subregion_fallback(
    lesion_group: Dict[str, Any],
    organ_panel: Optional[Dict[str, Any]],
) -> str:
    """Resolve subregion deterministically from Stage 3/Stage 1 metadata before defaulting."""
    largest = lesion_group.get("largest_lesion") or {}
    for candidate in (
        largest.get("anatomical_subregion"),
        lesion_group.get("anatomical_subregion"),
        lesion_group.get("subregion"),
        lesion_group.get("anatomical_location"),
    ):
        cleaned = clean_location_phrase(candidate)
        if cleaned and cleaned != "unspecified CT region":
            return cleaned

    prompt_l = str(lesion_group.get("prompt") or lesion_group.get("finding_name") or "").lower()
    if isinstance(organ_panel, dict):
        for cf in (
            (organ_panel.get("calcification_findings") or [])
            + (organ_panel.get("cyst_findings") or [])
            + (organ_panel.get("hepatic_mass_findings") or [])
        ):
            if not isinstance(cf, dict):
                continue
            fname = str(cf.get("finding_name") or "").lower()
            org = str(cf.get("organ") or "").replace("_", " ").lower()
            if (fname and fname in prompt_l) or (org and org in prompt_l):
                sub = clean_location_phrase(cf.get("subregion") or cf.get("anatomical_location"))
                if sub and sub != "unspecified CT region":
                    return sub
        org_map = organ_panel.get("organs") or {}
        if isinstance(org_map, dict):
            for oname in org_map:
                human_org = oname.replace("_", " ").lower()
                if any(tok in prompt_l for tok in human_org.split() if len(tok) > 3):
                    return human_org
    return "unspecified CT region"


def _is_contrast_enhancing_calcification_artifact(
    prompt_l: str,
    mean_hu: Optional[float],
    phase_curve: Optional[Dict[str, Any]],
) -> Optional[str]:
    """Return suppression reason if a candidate calcification/calculus enhances ΔHU > +25 HU."""
    is_calc_cand = any(k in prompt_l for k in ("calcif", "stone", "calcul")) or (
        mean_hu is not None and float(mean_hu) >= 130.0
    )
    if not is_calc_cand or not isinstance(phase_curve, dict):
        return None
    hu_nc = phase_curve.get("hu_non_contrast")
    if hu_nc is None:
        return None
    deltas = []
    for key in ("hu_arterial", "hu_portal_venous", "hu_delayed"):
        if phase_curve.get(key) is not None:
            deltas.append(float(phase_curve[key]) - float(hu_nc))
    if deltas and max(deltas) > 25.0:
        return (
            f"Expected vascular enhancement or excreted collecting-system contrast "
            f"(ΔHU={max(deltas):+.1f} HU > +25 HU); suppressed calcification/calculus alert."
        )
    return None


def classify_verified_lesion(
    lesion_group: Dict[str, Any],
    phase_curve: Optional[Dict[str, Any]] = None,
    merlin_phenotypes: Optional[Sequence[Dict[str, Any]]] = None,
    pillar0_findings: Optional[Sequence[str]] = None,
    medgemma_findings: Optional[Sequence[str]] = None,
    organ_panel: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Classify one verified Stage 3 lesion group independently into a structured Stage 4
    clinical category with consensus tier and ranked differential considerations.
    """
    prompt = str(lesion_group.get("prompt") or lesion_group.get("finding_name") or "lesion").strip()
    prompt_l = prompt.lower()
    largest = lesion_group.get("largest_lesion") or {}
    mean_hu = largest.get("mean_hu") if largest.get("mean_hu") is not None else lesion_group.get("mean_hu")
    hu_delta = lesion_group.get("hu_delta")
    atten_txt = str(lesion_group.get("attenuation_characterization") or "").lower()
    subregion = _resolve_subregion_fallback(lesion_group, organ_panel)
    sphericity = _compute_sphericity_proxy(largest.get("axis_dimensions_mm"))
    lesion_count = int(lesion_group.get("lesion_count") or 1)

    enhancement_pattern = str((phase_curve or {}).get("enhancement_pattern") or "")
    washout = bool((phase_curve or {}).get("venous_washout_flag", False))

    # 1. Deterministic feature-based category assignment (sub-120 HU lesions never labeled calcified!)
    if "lung" in prompt_l or "pulmonary" in prompt_l or (mean_hu is not None and float(mean_hu) < -100.0):
        category = "pulmonary_nodule_or_consolidation"
    elif (any(k in prompt_l for k in ("calcif", "stone", "calculus")) or (mean_hu is not None and float(mean_hu) >= 130.0)) and (
        mean_hu is None or float(mean_hu) >= 120.0
    ):
        category = "calcification_or_calculus"
    elif any(k in prompt_l for k in ("ascites", "effusion", "fluid")):
        category = "free_fluid"
    elif enhancement_pattern == "non_enhancing_cyst_range":
        category = "simple_cyst"
    elif enhancement_pattern == "arterial_hyperenhancing_with_washout" or washout:
        category = "hypervascular_mass"
    elif (
        mean_hu is not None
        and -10.0 <= float(mean_hu) <= 22.0
        and ("cyst" in prompt_l or "cystic" in atten_txt or (hu_delta is not None and float(hu_delta) <= -15.0))
    ):
        category = "simple_cyst"
    elif "cyst" in prompt_l or ("cystic" in atten_txt and enhancement_pattern == "progressive_or_venous_enhancing"):
        category = "complex_cystic_lesion" if enhancement_pattern == "progressive_or_venous_enhancing" else "simple_cyst"
    elif prompt_l in {"focal hepatic mass", "hepatic mass", "focal hepatic lesion"}:
        category = "focal_hepatic_mass_or_lesion"
    else:
        category = "solid_hypodense_mass"

    # 2. Cross-model corroboration count (never auto-stamp deterministic-only findings as VERIFIED_FINDING)
    supporting_models = list(
        lesion_group.get("supporting_models")
        or [str(lesion_group.get("source_model") or "Deterministic 3D HU/CC Gate")]
    )
    for m_item in merlin_phenotypes or []:
        lbl = str(m_item.get("label", "")).lower() if isinstance(m_item, dict) else str(m_item).lower()
        if any(tok in lbl for tok in prompt_l.split() if len(tok) > 3):
            if "Merlin 3D" not in supporting_models:
                supporting_models.append("Merlin 3D")
            break
    for p_item in pillar0_findings or []:
        if any(tok in str(p_item).lower() for tok in prompt_l.split() if len(tok) > 3):
            if "Pillar0-HeadCT" not in supporting_models:
                supporting_models.append("Pillar0-HeadCT")
            break
    for mg_item in medgemma_findings or []:
        if any(tok in str(mg_item).lower() for tok in prompt_l.split() if len(tok) > 3):
            if "MedGemma 2" not in supporting_models:
                supporting_models.append("MedGemma 2")
            break

    has_visual_corroboration = any(
        any(v in str(m) for v in ("MedGemma 2", "Pillar0-HeadCT"))
        for m in supporting_models
    )
    ver_status = "VERIFIED_FINDING" if has_visual_corroboration else "UNVERIFIED_CANDIDATE"
    consensus_tier = "VERIFIED_FINDING" if has_visual_corroboration else "INDETERMINATE_NEEDS_REVIEW"
    cal_obj = CalibrationAdapter.from_json_path().calibrate(
        detector_name=str(supporting_models[0]) if supporting_models else "det_hu_lesion",
        finding_category=category,
        raw_score=None,
        is_deterministic_rule=True,
    ).to_dict()

    # 3. Ranked differential considerations based on category + host organ
    if category == "simple_cyst":
        if "kidney" in prompt_l or "renal" in prompt_l or "kidney" in subregion.lower():
            diffs = ["Simple renal cortical cyst (Bosniak I)", "Minimally complex cyst (Bosniak II)"]
        elif "pancrea" in prompt_l or "pancreas" in subregion.lower():
            diffs = ["Pancreatic simple/retention cyst", "Branch-duct IPMN or pseudocyst"]
        else:
            diffs = ["Simple benign hepatic cyst", "Biliary hamartoma (von Meyenburg complex)"]
    elif category == "complex_cystic_lesion":
        diffs = ["Complex/septated cyst (Bosniak IIF/III)", "Cystic neoplasm", "Liquefied abscess / necrotic lesion"]
    elif category == "hypervascular_mass":
        diffs = ["Hepatocellular carcinoma (HCC, LI-RADS washout)", "Hypervascular metastasis (e.g., NET/RCC)", "Focal nodular hyperplasia (FNH)"]
    elif category == "calcification_or_calculus":
        if "pancrea" in prompt_l or "pancreas" in subregion.lower():
            diffs = ["Chronic calcific pancreatitis", "Calcified pancreatic neoplasm"]
        elif "gall" in prompt_l:
            diffs = ["Cholelithiasis (gallstone)", "Porcelain gallbladder focus / biliary sludge"]
        else:
            diffs = ["Nephrolithiasis / renal calculus", "Dystrophic parenchymal calcification"]
    elif category == "pulmonary_nodule_or_consolidation":
        diffs = ["Pulmonary metastatic disease", "Infectious / inflammatory consolidation", "Primary bronchogenic neoplasm"]
    elif category == "free_fluid":
        diffs = ["Peritoneal/pleural effusion (ascites/effusion)", "Post-inflammatory or reactive fluid collection"]
    else:
        if "liver" in prompt_l or "hepatic" in prompt_l or category == "focal_hepatic_mass_or_lesion":
            diffs = [
                "Hepatic metastatic disease (hepatic metastases; primary consideration)",
                "Primary hepatic neoplasm / cholangiocarcinoma",
                "Necrotic hepatic abscess / complex focal lesion",
            ]
        else:
            diffs = [f"Focal solid {prompt_l} (neoplastic vs. inflammatory)", "Correlate with contrast-enhanced multiphasic imaging & biopsy"]

    return {
        "finding_name": prompt,
        "lesion_category": category,
        "subregion_location": subregion,
        "lesion_count": lesion_count,
        "total_volume_cc": lesion_group.get("total_volume_cc"),
        "largest_diameter_mm": largest.get("max_3d_diameter_mm") or lesion_group.get("max_3d_diameter_mm"),
        "axis_dimensions_mm": largest.get("axis_dimensions_mm") or lesion_group.get("axis_dimensions_mm"),
        "slice_index": largest.get("slice_index") if largest.get("slice_index") is not None else lesion_group.get("slice_index"),
        "mean_hu": round(float(mean_hu), 2) if mean_hu is not None else None,
        "hu_delta": round(float(hu_delta), 2) if hu_delta is not None else None,
        "sphericity_proxy": sphericity,
        "multiphase_curve": phase_curve,
        "consensus_tier": consensus_tier,
        "verifier_status": ver_status,
        "calibrated_confidence": cal_obj,
        "supporting_models": supporting_models,
        "differential_considerations": diffs,
    }


def run_stage4_classification(
    stage3_payload: Dict[str, Any],
    phase_hu_volumes: Optional[Dict[str, Any]] = None,
    lesion_masks: Optional[Dict[str, Any]] = None,
    merlin_result: Optional[Dict[str, Any]] = None,
    pillar0_result: Optional[Dict[str, Any]] = None,
    medgemma_result: Optional[Dict[str, Any]] = None,
    organ_panel: Optional[Dict[str, Any]] = None,
    output_json_path: Optional[str | Path] = None,
) -> Dict[str, Any]:
    """
    Execute Stage 4 classification & attribution across all Stage 3 verified lesions.
    Writes `stage4_classifications.json`.
    """
    verified = stage3_payload.get("verified_lesions", []) or []
    masks = lesion_masks if isinstance(lesion_masks, dict) else (stage3_payload.get("_verified_masks") or {})
    merlin_phens = (merlin_result or {}).get("top_findings", []) if isinstance(merlin_result, dict) else []
    p0_findings = (pillar0_result or {}).get("findings", []) if isinstance(pillar0_result, dict) else []
    medgemma_findings = (medgemma_result or {}).get("visual_abnormalities", []) if isinstance(medgemma_result, dict) else []

    classified: List[Dict[str, Any]] = []
    suppressed_contrast_artifacts: List[Dict[str, Any]] = []
    for item in verified:
        if not isinstance(item, dict):
            continue
        prompt = str(item.get("prompt") or item.get("finding_name") or "")
        phase_curve = None
        if phase_hu_volumes and prompt in masks and masks[prompt] is not None:
            phase_curve = compute_multiphase_enhancement_curve(masks[prompt], phase_hu_volumes)

        largest_item = item.get("largest_lesion") or {}
        item_mean_hu = largest_item.get("mean_hu") if largest_item.get("mean_hu") is not None else item.get("mean_hu")
        sup_reason = _is_contrast_enhancing_calcification_artifact(prompt.lower(), item_mean_hu, phase_curve)
        if sup_reason:
            suppressed_contrast_artifacts.append(
                {
                    "finding_name": prompt,
                    "phase_curve": phase_curve,
                    "status": "suppressed_vascular_or_excreted_contrast",
                    "reason": sup_reason,
                }
            )
            continue

        classified.append(
            classify_verified_lesion(
                lesion_group=item,
                phase_curve=phase_curve,
                merlin_phenotypes=merlin_phens,
                pillar0_findings=p0_findings,
                medgemma_findings=medgemma_findings,
                organ_panel=organ_panel,
            )
        )

    contract = {
        "schema_version": "3.1.4",
        "stage": "stage4_classifications",
        "status": "COMPLETED",
        "classified_count": len(classified),
        "classified_findings": classified,
        "suppressed_contrast_artifacts": suppressed_contrast_artifacts,
    }

    if output_json_path is not None:
        dest = Path(output_json_path).expanduser().resolve()
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(json.dumps(contract, indent=2), encoding="utf-8")

    return contract
