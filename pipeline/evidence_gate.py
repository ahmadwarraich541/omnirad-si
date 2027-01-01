"""
Strict Evidence-Linked Findings Gate (`pipeline/evidence_gate.py`, v4.0 Sprint 4).

Pure-Python deterministic post-generation gate guaranteeing zero ungrounded positive claims
inside primary RSNA Findings / Impression:
  - Every positive finding sentence must bind to a valid `EvidenceLink` (`finding_id`, `region`,
    `series_uid`, `z_slice`, `mask_id`, `measurement_value`, `measurement_unit`, `mean_hu`,
    `source_detector`, `verifier_status`, `calibrated_confidence`).
  - Default mode (`strict_mode=False`): quarantines ungrounded positive VLM sentences and any
    claim linked to a `LIKELY_ARTIFACT` finding into a strictly separated `unverified_vlm_notes` list.
  - Strict mode (`strict_mode=True` / `--strict-evidence-gate`): drops ungrounded positive
    sentences completely and records `dropped_count`.
  - Never over-quarantines verified negative/normal statements (e.g., "No acute pleural effusion
    identified.") or `UNABLE_TO_ASSESS` / triage limitation disclosures.
"""

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from pipeline.calibration import CalibrationAdapter
from pipeline.schemas import (
    EvidenceGateResult,
    EvidenceLink,
    EvidenceLinkedSentence,
)


_POSITIVE_CLAIM_TERMS = (
    "mass",
    "tumor",
    "lesion",
    "nodule",
    "metastas",
    "carcinoma",
    "neoplasm",
    "cyst",
    "calculus",
    "calculi",
    "stone",
    "cholelithiasis",
    "nephrolithiasis",
    "calcification",
    "calcified",
    "effusion",
    "ascites",
    "hemorrhage",
    "hematoma",
    "bleed",
    "lymphadenopathy",
    "adenopathy",
    "lymph node",
    "axillary node",
    "mediastinal node",
    "enlarged node",
    "necrotic node",
    "thrombos",
    "aneurysm",
    "pneumothorax",
    "consolidation",
    "steatosis",
    "hepatomegaly",
    "splenomegaly",
    "atrophy",
    "sclerotic",
    "lytic",
    "fracture",
    "asymmetry",
    "skin thickening",
    "fibroid",
    "hydronephrosis",
    "abscess",
    "spiculated",
    "enhancing focus",
    "hypodense focus",
)

_ORGAN_KEYWORDS: Dict[str, Tuple[str, ...]] = {
    "liver": ("liver", "hepatic", "biliary"),
    "gallbladder": ("gallbladder", "chole", "biliary"),
    "spleen": ("spleen", "splen"),
    "pancreas": ("pancrea",),
    "kidney_right": ("right kidney", "right renal", "kidney", "renal"),
    "kidney_left": ("left kidney", "left renal", "kidney", "renal"),
    "lung_right": ("right lung", "right upper lobe", "right middle lobe", "right lower lobe", "lung", "pulmonary", "pleural"),
    "lung_left": ("left lung", "left upper lobe", "left lower lobe", "lung", "pulmonary", "pleural"),
    "breast_right": ("right breast", "breast"),
    "breast_left": ("left breast", "breast"),
    "heart": ("heart", "cardiac", "pericardial"),
    "aorta": ("aorta", "aortic"),
    "inferior_vena_cava": ("ivc", "inferior vena cava"),
    "portal_vein_and_splenic_vein": ("portal", "splenic vein"),
    "urinary_bladder": ("bladder", "urinary bladder"),
    "spine": ("spine", "vertebral"),
    "sacrum": ("sacrum", "sacral"),
}

_LIMITATION_PHRASES = (
    "unable to assess",
    "not included or not segmented",
    "outside primary fov",
    "limited assessment",
    "non-contrast ct acquisition",
    "cadt/triage priority",
    "cadt priority",
    "awaiting qualified radiologist sign-off",
    "awaiting radiologist sign-off",
    "verify all measurements",
    "ai decision-support draft",
    "not approved for standalone clinical diagnosis",
    "recommend thin-section",
    "correlate with multiphasic",
)

_NEGATIVE_MARKERS = (
    "no acute ",
    "no focal ",
    "no discrete ",
    "no extravesical ",
    "no deterministic ",
    "no free fluid",
    "no suspicious ",
    "no obvious",
    "without obvious",
    "no gross",
    "no significant",
    "no evidence of",
    "within normal limits",
    "normal appearance",
    "appears clear",
    "appear clear",
    "no pleural effusion",
    "no pericardial effusion",
    "no ascites",
    "no pneumothorax",
    "no hemorrhage",
    "no intracranial hemorrhage",
    "without deterministic",
    "without focal",
    "unremarkable",
    "normal caliber",
    "no mass ",
    "no nodule",
    "no cyst",
    "no calculus",
    "no calculi",
    "no calcification",
    "negative for ",
)

_QUANT_METRIC_RE = re.compile(r"\d+(?:\.\d+)?\s*(?:cc|ml|mm|cm|hu)\b", re.IGNORECASE)

_EXPLICIT_ID_PATTERN = re.compile(r"\[#([A-Za-z0-9_.-]+)\]")
_SPLIT_BOUNDARY_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\[(])")


def _infer_region_from_text(text: str) -> str:
    t = str(text or "").lower()
    if any(k in t for k in ("lung", "pulmonary", "pleura", "breast", "axilla", "mediastin", "thorax", "chest", "heart", "pericard")):
        return "thorax_breast_axilla"
    if any(k in t for k in ("bladder", "pelvi", "sacrum", "prostate", "uter", "spine", "bone", "sclerotic", "lytic")):
        return "pelvis_bones"
    if any(k in t for k in ("intracranial", "brain", "head", "ich", "subdural", "epidural", "subarachnoid")):
        return "head_ich"
    return "abdomen"


def _extract_tokens(text: str) -> Set[str]:
    stop = {
        "the", "and", "for", "with", "from", "into", "within", "near", "that", "this",
        "seen", "noted", "mean", "max", "min", "largest", "volume", "diameter", "review",
        "single", "model", "finding", "alert", "verify", "pacs", "screen", "candidate",
        "focal", "right", "left", "upper", "lower", "mid", "pole", "lobe",
    }
    return {w for w in re.findall(r"[a-z]{4,}", str(text or "").lower()) if w not in stop}


def _norm_verifier_status(raw: Any, default: str = "INDETERMINATE") -> str:
    s = str(raw or "").strip().upper()
    if s in {"VERIFIED_FINDING", "LIKELY_ARTIFACT", "INDETERMINATE", "UNVERIFIED_CANDIDATE", "SKIPPED"}:
        return s
    if "HIGH_CONFIDENCE" in s or s == "VERIFIED":
        return "VERIFIED_FINDING"
    if "ARTIFACT" in s:
        return "LIKELY_ARTIFACT"
    return default


def build_evidence_registry(
    series_uid: str = "primary",
    v4_candidates: Optional[Sequence[Any]] = None,
    v4_verifications: Optional[Dict[str, Any]] = None,
    pathology_findings: Optional[Sequence[Dict[str, Any]]] = None,
    stage4_classifications: Optional[Dict[str, Any]] = None,
    organ_panel: Optional[Dict[str, Any]] = None,
    primary_measurement: Optional[Dict[str, Any]] = None,
    calibration_adapter: Optional[CalibrationAdapter] = None,
    longitudinal_comparison: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """
    Build a deterministic lookup registry mapping every valid finding ID and organ/biomarker
    anchor to a validated `EvidenceLink` and its keyword/metric signature.
    """
    cal = calibration_adapter or CalibrationAdapter.from_json_path()
    ver_by_id = (v4_verifications or {}).get("verifications_by_id") if isinstance(v4_verifications, dict) else {}
    if not isinstance(ver_by_id, dict):
        ver_by_id = {}

    evidence_by_id: Dict[str, EvidenceLink] = {}
    entries: List[Dict[str, Any]] = []
    artifact_ids: Set[str] = set()
    calibrated_by_id: Dict[str, Dict[str, Any]] = {}

    def _register(
        link: EvidenceLink,
        label: str,
        keywords: Set[str],
        is_organ_only: bool = False,
        cal_dict: Optional[Dict[str, Any]] = None,
        extra_numbers: Sequence[float] = (),
    ) -> None:
        fid = link.finding_id
        evidence_by_id[fid] = link
        if cal_dict is not None:
            calibrated_by_id[fid] = cal_dict
        if link.verifier_status == "LIKELY_ARTIFACT":
            artifact_ids.add(fid)
        nums: Set[float] = {round(float(x), 1) for x in extra_numbers if x is not None}
        if link.measurement_value is not None:
            nums.add(round(float(link.measurement_value), 1))
        if link.mean_hu is not None:
            nums.add(round(float(link.mean_hu), 1))
        entries.append(
            {
                "finding_id": fid,
                "link": link,
                "label": label,
                "keywords": set(keywords),
                "is_organ_only": bool(is_organ_only),
                "is_artifact": bool(link.verifier_status == "LIKELY_ARTIFACT"),
                "numbers": nums,
            }
        )

    # 1. Sprint 2/3 v4_candidates paired with Sprint 3 v4_verifications
    for idx, raw_c in enumerate(v4_candidates or (), start=1):
        cd = raw_c.to_dict() if hasattr(raw_c, "to_dict") else (dict(raw_c) if isinstance(raw_c, dict) else {})
        if not cd:
            continue
        fid = str(cd.get("finding_id") or f"cand_{idx:02d}")
        ver_info = ver_by_id.get(fid) if isinstance(ver_by_id.get(fid), dict) else {}
        ver_status = _norm_verifier_status(ver_info.get("verifier_status") or cd.get("verifier_status"), default="INDETERMINATE")
        src_det = str(cd.get("source_detector") or "v4_detector")
        ftype = str(cd.get("finding_type") or "candidate")
        loc = str(cd.get("anatomical_location") or "")
        cal_raw = cd.get("calibrated_confidence")
        if isinstance(cal_raw, dict):
            cal_obj_d = cal_raw
        else:
            raw_sc = cd.get("raw_score") if cd.get("raw_score") is not None else ver_info.get("verifier_raw_score")
            cal_obj_d = cal.calibrate(src_det, ftype, raw_sc, is_deterministic_rule=("det_hu" in src_det.lower() and raw_sc is None)).to_dict()

        diam = cd.get("max_3d_diameter_mm")
        vol = cd.get("volume_cc")
        meas_val = float(diam) if diam is not None else (float(vol) if vol is not None else None)
        meas_unit = "mm" if diam is not None else ("cc" if vol is not None else None)
        z_sl = cd.get("peak_z_coarse") if cd.get("peak_z_coarse") is not None else cd.get("peak_z_native")
        link = EvidenceLink(
            finding_id=fid,
            region=str(cd.get("region") or _infer_region_from_text(f"{ftype} {loc}")),
            series_uid=str(cd.get("series_uid") or series_uid),
            z_slice=int(z_sl) if z_sl is not None else None,
            mask_id=str(cd.get("mask_id")) if cd.get("mask_id") is not None else None,
            measurement_value=meas_val,
            measurement_unit=meas_unit,
            mean_hu=float(cd["mean_hu"]) if cd.get("mean_hu") is not None else None,
            source_detector=src_det,
            verifier_status=ver_status,  # type: ignore[arg-type]
            calibrated_confidence=cal_obj_d.get("calibrated_probability"),
        )
        kw = _extract_tokens(f"{ftype.replace('_', ' ')} {loc}")
        _register(link, f"{ftype} {loc}", kw, is_organ_only=False, cal_dict=cal_obj_d, extra_numbers=[v for v in (diam, vol) if v is not None])

    # 2. Stage 4 classified findings & pathology findings
    s4_list = (stage4_classifications or {}).get("classified_findings", []) if isinstance(stage4_classifications, dict) else []
    combined_pfs: List[Dict[str, Any]] = []
    if s4_list:
        combined_pfs.extend(x for x in s4_list if isinstance(x, dict))
    for pf in pathology_findings or ():
        if isinstance(pf, dict):
            combined_pfs.append(pf)

    for idx, pf in enumerate(combined_pfs, start=1):
        fid = str(pf.get("finding_id") or f"pf_{idx:02d}")
        if fid in evidence_by_id:
            continue
        fname = str(pf.get("finding_name") or pf.get("prompt") or pf.get("finding") or "finding")
        loc = str(pf.get("subregion_location") or pf.get("anatomical_location") or "")
        z_cand = pf.get("slice_index")
        reg_cand = _infer_region_from_text(f"{fname} {loc}")
        kw_cand = _extract_tokens(f"{fname} {loc}")
        # Prevent duplicate pf_01 / pf_02 entries for the same organ/family/Z already registered from v4_candidates
        dup_existing = False
        for ent in entries:
            if ent["is_organ_only"]:
                continue
            if ent["link"].region != reg_cand:
                continue
            z_ent = ent["link"].z_slice
            z_close = (z_cand is None) or (z_ent is None) or (abs(int(z_cand) - int(z_ent)) <= 6)
            if z_close and len(kw_cand & ent["keywords"]) >= 2:
                dup_existing = True
                break
        if dup_existing:
            continue
        ver_info = ver_by_id.get(fid) if isinstance(ver_by_id.get(fid), dict) else {}
        ver_status = _norm_verifier_status(
            ver_info.get("verifier_status") or pf.get("verifier_status") or pf.get("consensus_tier"),
            default="INDETERMINATE",
        )
        mods = pf.get("supporting_models") or [pf.get("source_model") or "deterministic_hu_detector"]
        src_det = str(mods[0] if isinstance(mods, list) and mods else mods)
        cat = str(pf.get("lesion_category") or fname)
        cal_raw = pf.get("calibrated_confidence")
        if isinstance(cal_raw, dict):
            cal_obj_d = cal_raw
        else:
            prob_pct = pf.get("confidence_pct") if pf.get("confidence_pct") is not None else pf.get("probability_pct")
            raw_sc = (float(prob_pct) / 100.0) if prob_pct is not None else None
            cal_obj_d = cal.calibrate(src_det, cat, raw_sc, is_deterministic_rule=(raw_sc is None)).to_dict()

        diam = pf.get("largest_diameter_mm") if pf.get("largest_diameter_mm") is not None else pf.get("max_3d_diameter_mm")
        vol = pf.get("total_volume_cc") if pf.get("total_volume_cc") is not None else pf.get("volume_cc")
        meas_val = float(diam) if diam is not None else (float(vol) if vol is not None else None)
        meas_unit = "mm" if diam is not None else ("cc" if vol is not None else None)
        z_sl = pf.get("slice_index")
        link = EvidenceLink(
            finding_id=fid,
            region=_infer_region_from_text(f"{fname} {loc}"),
            series_uid=str(series_uid),
            z_slice=int(z_sl) if z_sl is not None else None,
            mask_id=str(pf.get("mask_id") or fid),
            measurement_value=meas_val,
            measurement_unit=meas_unit,
            mean_hu=float(pf["mean_hu"]) if pf.get("mean_hu") is not None else None,
            source_detector=src_det,
            verifier_status=ver_status,  # type: ignore[arg-type]
            calibrated_confidence=cal_obj_d.get("calibrated_probability"),
        )
        kw = _extract_tokens(f"{fname} {cat.replace('_', ' ')} {loc}")
        _register(link, f"{fname} {loc}", kw, is_organ_only=False, cal_dict=cal_obj_d, extra_numbers=[v for v in (diam, vol) if v is not None])

    # 3. Deterministic organ_panel biomarkers + quantified organs
    panel = organ_panel if isinstance(organ_panel, dict) else {}
    for list_key, prefix, det_name in (
        ("hepatic_mass_findings", "hep_mass", "det_hu_hepatic_mass"),
        ("cyst_findings", "det_cyst", "det_hu_cyst"),
        ("calcification_findings", "det_calc", "det_hu_calcification"),
        ("diffuse_disease_flags", "det_diff", "det_hu_diffuse"),
        ("chest_screen_flags", "det_chest", "det_hu_chest"),
        ("bone_screen_flags", "det_bone", "det_hu_bone"),
    ):
        for idx, item in enumerate(panel.get(list_key) or (), start=1):
            if not isinstance(item, dict):
                continue
            fid = str(item.get("finding_id") or f"{prefix}_{idx:02d}")
            if fid in evidence_by_id:
                continue
            fname = str(item.get("finding_name") or item.get("flag_type") or prefix)
            loc = str(item.get("anatomical_location") or item.get("subregion") or item.get("organ") or "")
            detail = str(item.get("detail") or "")
            diam = item.get("max_3d_diameter_mm")
            vol = item.get("volume_cc")
            hu = item.get("mean_hu") if item.get("mean_hu") is not None else item.get("peak_hu")
            z_sl = item.get("slice_index")
            cal_obj_d = cal.calibrate(det_name, fname, None, is_deterministic_rule=True).to_dict()
            link = EvidenceLink(
                finding_id=fid,
                region=_infer_region_from_text(f"{fname} {loc} {detail}"),
                series_uid=str(series_uid),
                z_slice=int(z_sl) if z_sl is not None else None,
                mask_id=str(item.get("mask_id") or fid),
                measurement_value=float(diam) if diam is not None else (float(vol) if vol is not None else None),
                measurement_unit="mm" if diam is not None else ("cc" if vol is not None else None),
                mean_hu=float(hu) if hu is not None else None,
                source_detector=det_name,
                verifier_status="INDETERMINATE",
                calibrated_confidence=cal_obj_d.get("calibrated_probability"),
            )
            kw = _extract_tokens(f"{fname.replace('_', ' ')} {loc} {detail}")
            _register(link, f"{fname} {loc}", kw, is_organ_only=False, cal_dict=cal_obj_d, extra_numbers=[v for v in (diam, vol) if v is not None])

    org_map = panel.get("organs") or {}
    for org_key, oinfo in org_map.items():
        if not isinstance(oinfo, dict):
            continue
        fid = f"org_{org_key}"
        bbox = oinfo.get("bbox")
        z_mid = ((int(bbox[4]) + int(bbox[5])) // 2) if isinstance(bbox, (list, tuple)) and len(bbox) >= 6 else None
        cal_obj_d = cal.calibrate("canonical_organ_atlas", org_key, None, is_deterministic_rule=True).to_dict()
        vol = oinfo.get("volume_cc")
        diam = oinfo.get("max_3d_diameter_mm")
        hu = oinfo.get("mean_hu")
        link = EvidenceLink(
            finding_id=fid,
            region=_infer_region_from_text(org_key),
            series_uid=str(series_uid),
            z_slice=z_mid,
            mask_id=fid,
            measurement_value=float(vol) if vol is not None else None,
            measurement_unit="cc" if vol is not None else None,
            mean_hu=float(hu) if hu is not None else None,
            source_detector="canonical_organ_atlas",
            verifier_status="VERIFIED_FINDING",
            calibrated_confidence=None,
        )
        kw = set(_ORGAN_KEYWORDS.get(org_key, (org_key.replace("_", " "),)))
        _register(link, f"organ {org_key}", kw, is_organ_only=True, cal_dict=cal_obj_d, extra_numbers=[v for v in (vol, diam) if v is not None])

    extra_fl = panel.get("extravesical_peritoneal_fluid") or {}
    if isinstance(extra_fl, dict) and extra_fl.get("detected"):
        fid = "det_extravesical_fluid"
        cal_obj_d = cal.calibrate("det_hu_fluid", "ascites", None, is_deterministic_rule=True).to_dict()
        link = EvidenceLink(
            finding_id=fid,
            region="abdomen",
            series_uid=str(series_uid),
            z_slice=None,
            mask_id=fid,
            measurement_value=float(extra_fl["volume_cc"]) if extra_fl.get("volume_cc") is not None else None,
            measurement_unit="cc" if extra_fl.get("volume_cc") is not None else None,
            mean_hu=float(extra_fl["mean_hu"]) if extra_fl.get("mean_hu") is not None else None,
            source_detector="det_hu_fluid",
            verifier_status="INDETERMINATE",
            calibrated_confidence=None,
        )
        _register(link, "extravesical peritoneal fluid ascites", {"fluid", "peritoneal", "ascites", "extravesical"}, is_organ_only=False, cal_dict=cal_obj_d)

    # 4. Primary measurement fallback anchor
    if isinstance(primary_measurement, dict) and primary_measurement.get("detected"):
        fid = "org_primary"
        if fid not in evidence_by_id:
            pname = str(primary_measurement.get("prompt") or "target_organ")
            vol = primary_measurement.get("volume_cc")
            diam = primary_measurement.get("max_diameter_mm")
            cent = primary_measurement.get("centroid_voxel")
            z_mid = int(round(cent[2])) if isinstance(cent, (list, tuple)) and len(cent) >= 3 else None
            cal_obj_d = cal.calibrate(str(primary_measurement.get("model_name") or "primary_seg"), pname, None, is_deterministic_rule=True).to_dict()
            link = EvidenceLink(
                finding_id=fid,
                region=_infer_region_from_text(pname),
                series_uid=str(series_uid),
                z_slice=z_mid,
                mask_id=fid,
                measurement_value=float(vol) if vol is not None else None,
                measurement_unit="cc" if vol is not None else None,
                mean_hu=None,
                source_detector=str(primary_measurement.get("model_name") or "primary_seg"),
                verifier_status="VERIFIED_FINDING",
                calibrated_confidence=None,
            )
            _register(link, pname, _extract_tokens(pname), is_organ_only=("hemorrhage" not in pname.lower()), cal_dict=cal_obj_d, extra_numbers=[v for v in (vol, diam) if v is not None])

    # 5. Longitudinal Comparison deltas (enrich existing 3D entries & register RESOLVED prior findings)
    if isinstance(longitudinal_comparison, dict):
        for idx, d in enumerate(longitudinal_comparison.get("deltas") or (), start=1):
            if not isinstance(d, dict):
                continue
            status_l = str(d.get("status") or "").upper()
            cur_fid = str(d.get("current_finding_id") or "").strip()
            pri_fid = str(d.get("prior_finding_id") or "").strip()
            org = str(d.get("organ") or "unspecified")
            lat = str(d.get("laterality") or "")
            cat = str(d.get("finding_category") or "finding")
            extra_nums = [
                v for v in (
                    d.get("current_diameter_mm"),
                    d.get("prior_diameter_mm"),
                    d.get("diameter_delta_mm"),
                    d.get("diameter_delta_pct"),
                    d.get("current_volume_cc"),
                    d.get("prior_volume_cc"),
                    d.get("volume_delta_cc"),
                    d.get("volume_delta_pct"),
                )
                if v is not None
            ]
            # Enrich matching existing 3D entry's numbers set without overwriting it
            if cur_fid and cur_fid in evidence_by_id:
                for ent in entries:
                    if ent["finding_id"] == cur_fid:
                        for nv in extra_nums:
                            ent["numbers"].add(round(float(nv), 1))
                        if status_l:
                            ent["keywords"].add(status_l.lower())
                        break
                continue
            fid = cur_fid or pri_fid or f"long_{idx:02d}"
            if fid in evidence_by_id:
                continue
            meas_val = (
                float(d["current_diameter_mm"]) if d.get("current_diameter_mm") is not None
                else (float(d["prior_diameter_mm"]) if d.get("prior_diameter_mm") is not None else None)
            )
            cal_obj_l = cal.calibrate("longitudinal_comparison", cat, None, is_deterministic_rule=True).to_dict()
            link = EvidenceLink(
                finding_id=fid,
                region=_infer_region_from_text(f"{org} {cat}"),
                series_uid=str(series_uid),
                z_slice=None,
                mask_id=fid,
                measurement_value=meas_val,
                measurement_unit="mm" if meas_val is not None else None,
                mean_hu=None,
                source_detector="longitudinal_comparison",
                verifier_status="VERIFIED_FINDING" if status_l in {"RESOLVED", "ENLARGING", "REGRESSING", "STABLE", "NEW"} else "INDETERMINATE",
                calibrated_confidence=None,
            )
            kw = _extract_tokens(f"{org} {lat} {cat.replace('_', ' ')} {status_l.lower()}")
            if status_l:
                kw.add(status_l.lower())
            _register(link, f"longitudinal {status_l} {lat} {org} {cat}", kw, is_organ_only=False, cal_dict=cal_obj_l, extra_numbers=extra_nums)

    return {
        "evidence_by_id": evidence_by_id,
        "entries": entries,
        "artifact_finding_ids": artifact_ids,
        "calibrated_by_id": calibrated_by_id,
    }


_LEAD_TAGGED_LINE_RE = re.compile(
    r"^\s*(?:[-*•]\s*|\d+[\.\)]\s*)?(?:(?:Verified|Candidate)\s+finding\s*)?\[#([A-Za-z0-9_.-]+)\]",
    re.IGNORECASE,
)


def _split_clinical_sentences(text: str) -> List[str]:
    return [s for s, _ in _split_clinical_sentences_with_inherited_ids(text)]


def _split_clinical_sentences_with_inherited_ids(text: str) -> List[Tuple[str, Tuple[str, ...]]]:
    raw = str(text or "").strip()
    if not raw:
        return []
    out: List[Tuple[str, Tuple[str, ...]]] = []
    for line in raw.splitlines():
        ln = line.strip()
        if not ln:
            continue
        parts = [p.strip() for p in _SPLIT_BOUNDARY_RE.split(ln) if p.strip()]
        if not parts:
            continue
        m_lead = _LEAD_TAGGED_LINE_RE.match(ln)
        lead_ids: Tuple[str, ...] = tuple(_EXPLICIT_ID_PATTERN.findall(parts[0])) if m_lead else ()
        for i, pc in enumerate(parts):
            explicit_here = tuple(_EXPLICIT_ID_PATTERN.findall(pc))
            if explicit_here:
                if m_lead:
                    lead_ids = explicit_here
                out.append((pc, ()))
            elif i > 0 and lead_ids:
                out.append((pc, lead_ids))
            else:
                out.append((pc, ()))
    return out


def _is_limitation_or_triage_sentence(sent: str) -> bool:
    sl = sent.lower()
    return any(p in sl for p in _LIMITATION_PHRASES)


def _contains_positive_pathology_claim(sent: str) -> bool:
    sl = sent.lower()
    if "unsegmented regional review" in sl:
        return True
    # Remove negated clauses spanning comma-separated lists up to sentence/contrast boundaries
    scrubbed = re.sub(
        r"\b(?:no obvious|without obvious|no gross|no evidence of|free of|absence of|negative for|without|no)\s+"
        r"[^.;]+?(?=(?:[.;]|\bbut\b|\bhowever\b|\bexcept\b|\balthough\b|$))",
        " ",
        sl,
    )
    return any(term in scrubbed for term in _POSITIVE_CLAIM_TERMS)


def _is_negative_or_normal_sentence(sent: str) -> bool:
    sl = sent.lower()
    if any(m in sl for m in _NEGATIVE_MARKERS) and not _contains_positive_pathology_claim(sent):
        return True
    return False


def _sent_has_region_hint(text: str) -> Optional[str]:
    tl = text.lower()
    if any(k in tl for k in ("lung", "pulmonary", "pleura", "breast", "axilla", "mediastin", "thorax", "chest", "heart", "pericard")):
        return "thorax_breast_axilla"
    if any(k in tl for k in ("liver", "hepatic", "biliary", "gallbladder", "spleen", "splen", "pancrea", "kidney", "renal", "adrenal", "abdom", "periton")):
        return "abdomen"
    if any(k in tl for k in ("bladder", "pelvi", "sacrum", "prostate", "uter", "spine", "bone", "sclerotic", "lytic")):
        return "pelvis_bones"
    if any(k in tl for k in ("intracranial", "brain", "head", "ich", "subdural", "epidural", "subarachnoid")):
        return "head_ich"
    return None


def _match_sentence_to_evidence(
    sent: str,
    registry: Dict[str, Any],
    inherited_ids: Sequence[str] = (),
) -> Tuple[List[EvidenceLink], bool, Optional[str]]:
    """
    Match a sentence to registry evidence links.
    Returns `(links, needs_evidence, quarantine_reason)`.
    """
    evidence_by_id: Dict[str, EvidenceLink] = registry.get("evidence_by_id") or {}
    entries: List[Dict[str, Any]] = registry.get("entries") or []
    artifact_ids: Set[str] = registry.get("artifact_finding_ids") or set()

    # 0. Reject raw unsegmented fallback review headers from primary prose
    if "unsegmented regional review" in sent.lower():
        return ([], True, "regional_fallback_unsegmented_review")

    # 1. Explicit `[#finding_id]` citations take highest precedence
    explicit_ids = _EXPLICIT_ID_PATTERN.findall(sent)
    if explicit_ids:
        if "malformed verifier output" in sent.lower():
            return ([], False, None)
        valid_links: List[EvidenceLink] = []
        for fid in explicit_ids:
            if fid in artifact_ids:
                return ([], True, f"linked_finding_{fid}_marked_LIKELY_ARTIFACT")
            if fid in evidence_by_id:
                valid_links.append(evidence_by_id[fid])
            else:
                return ([], True, f"unknown_finding_id_{fid}")
        return (valid_links, True, None)

    # 1b. Propagate `[#finding_id]` across continuation sentences of the same verified bullet block
    if inherited_ids and not _is_negative_or_normal_sentence(sent) and not _is_limitation_or_triage_sentence(sent):
        inh_links: List[EvidenceLink] = []
        has_missing = False
        for fid in inherited_ids:
            if fid in artifact_ids:
                return ([], True, f"linked_finding_{fid}_marked_LIKELY_ARTIFACT")
            if fid in evidence_by_id:
                inh_links.append(evidence_by_id[fid])
            else:
                has_missing = True
        if inh_links and not has_missing:
            sent_reg_inh = _sent_has_region_hint(sent.lower())
            if sent_reg_inh is None or any(lnk.region == sent_reg_inh for lnk in inh_links):
                return (inh_links, True, None)

    # 2. Limitation / triage / normal-negative / verifier-error disclosures are never over-quarantined
    if "malformed verifier output" in sent.lower():
        return ([], False, None)
    if _is_limitation_or_triage_sentence(sent):
        return ([], False, None)
    has_pos_claim = _contains_positive_pathology_claim(sent)
    if _is_negative_or_normal_sentence(sent):
        return ([], False, None)

    sent_lower = sent.lower()
    sent_region = _sent_has_region_hint(sent_lower)
    sl_tokens = _extract_tokens(sent)
    best_pos_matches: List[Tuple[int, Dict[str, Any]]] = []
    artifact_matches: List[Tuple[int, Dict[str, Any]]] = []
    organ_matches: List[Dict[str, Any]] = []

    for ent in entries:
        ekw: Set[str] = ent["keywords"]
        if not ekw:
            continue
        ent_region = ent["link"].region
        if ent["is_organ_only"]:
            if any(k in sent_lower for k in ekw):
                organ_matches.append(ent)
            continue
        # Block cross-region keyword bleed (e.g., hepatic "mass" must NOT ground a "breast mass"!)
        if sent_region is not None and ent_region != sent_region:
            continue
        overlap = len(sl_tokens & ekw)
        # Require >=2 shared informative tokens (e.g. organ + finding noun), OR >=1 token when
        # sentence carries no competing anatomical region and token is a specific pathology noun
        generic_nouns = {"mass", "tumor", "lesion", "nodule", "cyst", "stone", "node", "fluid", "focus"}
        non_generic_hits = [w for w in (sl_tokens & ekw) if w not in generic_nouns]
        matched = (overlap >= 2) or (len(non_generic_hits) >= 1 and any(w in _POSITIVE_CLAIM_TERMS for w in non_generic_hits))
        if matched:
            if ent["is_artifact"]:
                artifact_matches.append((overlap, ent))
            else:
                best_pos_matches.append((overlap, ent))

    if has_pos_claim:
        if artifact_matches and not best_pos_matches:
            top_art = sorted(artifact_matches, key=lambda t: -t[0])[0][1]
            return ([], True, f"matched_finding_{top_art['finding_id']}_marked_LIKELY_ARTIFACT")
        if best_pos_matches:
            max_ov = max(ov for ov, _ in best_pos_matches)
            top_links = [ent["link"] for ov, ent in best_pos_matches if ov == max_ov]
            return (top_links[:3], True, None)
        return ([], True, "ungrounded_positive_vlm_claim_without_evidence_link")

    # Attach organ-atlas links ONLY when the sentence cites quantitative measurements (never on qualitative normal lines)
    if organ_matches and _QUANT_METRIC_RE.search(sent):
        return ([ent["link"] for ent in organ_matches[:3]], False, None)
    return ([], False, None)


def enforce_evidence_gate(
    report_dict: Dict[str, Any],
    registry: Dict[str, Any],
    strict_mode: bool = False,
    regional_fallback_reviews: Optional[Sequence[Dict[str, Any]]] = None,
) -> Tuple[Dict[str, Any], EvidenceGateResult]:
    """
    Validate every positive sentence in `findings`, `findings_by_system`, and `impression`
    against `registry`. Default mode quarantines ungrounded/artifact-linked claims into
    `unverified_vlm_notes`; `strict_mode=True` drops them completely.
    """
    gated = dict(report_dict)
    verified_sentences: List[EvidenceLinkedSentence] = []
    quarantined_notes: List[EvidenceLinkedSentence] = []
    violation_reasons: List[str] = []
    dropped_count = 0
    sent_counter = 0

    def _next_id(prefix: str) -> str:
        nonlocal sent_counter
        sent_counter += 1
        return f"{prefix}_{sent_counter:03d}"

    def _process_sentence(section: str, raw_sent: str, inherited_ids: Sequence[str] = ()) -> bool:
        """Return True if sentence stays in primary report; False if quarantined/dropped."""
        nonlocal dropped_count
        links, _needs_ev, q_reason = _match_sentence_to_evidence(raw_sent, registry, inherited_ids=inherited_ids)
        if q_reason is not None:
            violation_reasons.append(f"{section}: {q_reason}")
            if strict_mode:
                dropped_count += 1
            else:
                quarantined_notes.append(
                    EvidenceLinkedSentence(
                        sentence_id=_next_id("q"),
                        section=section,
                        text=raw_sent,
                        evidence_links=(),
                        quarantined=True,
                        quarantine_reason=q_reason,
                    )
                )
            return False

        verified_sentences.append(
            EvidenceLinkedSentence(
                sentence_id=_next_id("s"),
                section=section,
                text=raw_sent,
                evidence_links=tuple(links),
                quarantined=False,
                quarantine_reason=None,
            )
        )
        return True

    # 1. Findings narrative
    kept_findings: List[str] = []
    for sent, inh_ids in _split_clinical_sentences_with_inherited_ids(str(gated.get("findings") or "")):
        if _process_sentence("findings", sent, inherited_ids=inh_ids):
            kept_findings.append(sent)
    if not kept_findings:
        kept_findings.append(
            "No unquarantined positive findings remained after Evidence Gate validation; review structured organ metrics and limitations below."
        )
    gated["findings"] = " ".join(kept_findings)

    # 2. RSNA findings_by_system
    fbs = gated.get("findings_by_system")
    if isinstance(fbs, dict):
        new_fbs: Dict[str, str] = {}
        for sys_key, sys_val in fbs.items():
            kept_sys = [
                sent
                for sent, inh_ids in _split_clinical_sentences_with_inherited_ids(str(sys_val or ""))
                if _process_sentence(f"findings_by_system.{sys_key}", sent, inherited_ids=inh_ids)
            ]
            new_fbs[sys_key] = " ".join(kept_sys) if kept_sys else "No evidence-linked positive finding retained for this system."
        gated["findings_by_system"] = new_fbs

    # 3. Impression list (re-numbered cleanly)
    raw_imp = gated.get("impression") or []
    if isinstance(raw_imp, str):
        raw_imp = [ln.strip() for ln in raw_imp.splitlines() if ln.strip()]
    kept_imp: List[str] = []
    for entry in raw_imp:
        clean_entry = re.sub(r"^\d+[\.\)]\s*", "", str(entry or "")).strip()
        if not clean_entry:
            continue
        if _process_sentence("impression", clean_entry):
            kept_imp.append(clean_entry)
    if not kept_imp:
        kept_imp.append(
            "No evidence-linked positive finding retained; awaiting qualified radiologist review."
        )
    gated["impression"] = [f"{i}. {txt}" for i, txt in enumerate(kept_imp, start=1)]

    # 4. Exclude LIKELY_ARTIFACT items from active pathology_findings list
    artifact_ids: Set[str] = registry.get("artifact_finding_ids") or set()
    kept_pfs: List[Dict[str, Any]] = []
    for pf in gated.get("pathology_findings") or []:
        if not isinstance(pf, dict):
            continue
        pf_fid = str(pf.get("finding_id") or "")
        pf_ver = str(pf.get("verifier_status") or "").upper()
        if pf_ver == "LIKELY_ARTIFACT" or (pf_fid and pf_fid in artifact_ids):
            q_rsn = f"pathology_finding_{pf_fid or pf.get('finding_name', 'item')}_marked_LIKELY_ARTIFACT"
            violation_reasons.append(q_rsn)
            if strict_mode:
                dropped_count += 1
            else:
                quarantined_notes.append(
                    EvidenceLinkedSentence(
                        sentence_id=_next_id("q"),
                        section="pathology_findings",
                        text=f"{pf.get('finding_name') or pf.get('finding') or 'Candidate'} ({pf.get('anatomical_location') or 'CT'}): excluded as LIKELY_ARTIFACT.",
                        evidence_links=(),
                        quarantined=True,
                        quarantine_reason=q_rsn,
                    )
                )
            continue
        kept_pfs.append(pf)
    gated["pathology_findings"] = kept_pfs

    # 5. Unsegmented regional fallback review notes (`detector_confirmed=False`) never enter primary Findings
    seen_q_keys: Set[str] = {
        " ".join(re.sub(r"\*\*+", "", q.text).lower().split()) for q in quarantined_notes
    }
    for fb in regional_fallback_reviews or ():
        if not isinstance(fb, dict) or fb.get("detector_confirmed"):
            continue
        raw_txt = str(fb.get("summary_text") or "").strip()
        clean_txt = re.sub(r"\*\*([^*]+)\*\*", r"\1", raw_txt).replace("**", "").strip()
        if not clean_txt or _is_negative_or_normal_sentence(clean_txt):
            continue
        q_key = " ".join(clean_txt.lower().split())
        if q_key in seen_q_keys:
            continue
        seen_q_keys.add(q_key)
        q_rsn = f"regional_fallback_unsegmented_review_{fb.get('region', 'unknown')}"
        if strict_mode:
            dropped_count += 1
        else:
            quarantined_notes.append(
                EvidenceLinkedSentence(
                    sentence_id=_next_id("q"),
                    section=f"regional_fallback.{fb.get('region', 'unknown')}",
                    text=clean_txt,
                    evidence_links=(),
                    quarantined=True,
                    quarantine_reason=q_rsn,
                )
            )

    # Deduplicate quarantined_notes cleanly while preserving order
    dedup_q: List[EvidenceLinkedSentence] = []
    seen_final_q: Set[str] = set()
    for q in quarantined_notes:
        qk = " ".join(re.sub(r"\*\*+", "", q.text).lower().split())
        if qk not in seen_final_q:
            seen_final_q.add(qk)
            dedup_q.append(q)
    quarantined_notes = dedup_q

    # Deduplicate collected EvidenceLink objects
    unique_links: List[Dict[str, Any]] = []
    seen_link_ids: Set[str] = set()
    for vs in verified_sentences:
        for lnk in vs.evidence_links:
            if lnk.finding_id not in seen_link_ids:
                seen_link_ids.add(lnk.finding_id)
                unique_links.append(lnk.to_dict())

    gate_res = EvidenceGateResult(
        passed=(dropped_count == 0 and len(quarantined_notes) == 0),
        verified_sentences=tuple(verified_sentences),
        unverified_vlm_notes=tuple(quarantined_notes),
        dropped_count=dropped_count,
        quarantined_count=len(quarantined_notes),
        violation_reasons=tuple(violation_reasons),
    )

    gated["evidence_links"] = unique_links
    gated["evidence_linked_sentences"] = [s.to_dict() for s in verified_sentences]
    gated["unverified_vlm_notes"] = [q.to_dict() for q in quarantined_notes]
    gated["evidence_gate"] = {
        "passed": gate_res.passed,
        "mode": "strict_drop" if strict_mode else "quarantine",
        "verified_sentence_count": len(verified_sentences),
        "quarantined_count": gate_res.quarantined_count,
        "dropped_count": gate_res.dropped_count,
        "evidence_link_count": len(unique_links),
        "violation_reasons": list(gate_res.violation_reasons),
        "calibrated_by_id": dict(registry.get("calibrated_by_id") or {}),
    }
    return gated, gate_res
