"""
Clinical Context Ingestion Engine (`pipeline/clinical_context.py`, v4.1 Sprint 5).

Deterministic-first, zero-overhead (<30 MB RAM, 0 MB VRAM, <0.2 s when no PDF libs loaded)
clinical context parser accepting:
  - FHIR R4 JSON bundles (`Condition`, `Procedure`, `Observation`, `DiagnosticReport`;
    explicitly ignoring `Patient` identifying fields)
  - Lab report text/PDF (`creatinine`, `eGFR`, `bilirubin`, `ALT`/`AST`, `CEA`, `CA 15-3`,
    `CA-125`, `PSA`) with automatic `renal_risk_flag`
  - Prior radiology report text/PDF decomposed into `FindingAttributeRecord` slots
  - Free-text clinical indication

Lazy imports `pypdf`/`pdfplumber` strictly when a `.pdf` path is supplied, degrading cleanly
to `UnableToAssessFlag(MODEL_WEIGHTS_UNAVAILABLE)` if neither PDF parser is installed.
Scrubs obvious raw PII (`PatientName`, phone, CNIC, MRN, PIN) before logging or VLM prompts.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

from pipeline.attribute_embedder import (
    normalize_finding_category,
    normalize_laterality,
    normalize_organ_compartment,
)
from pipeline.schemas import FindingAttributeRecord, UnableToAssessFlag


_LAB_PATTERNS: Tuple[Tuple[str, str], ...] = (
    ("creatinine", r"\b(?:serum\s+)?creatinine\b[^\d]{0,18}(\d+(?:\.\d+)?)\s*(mg/dL|umol/L|µmol/L)?"),
    ("egfr", r"\be?gfr\b[^\d]{0,18}(\d+(?:\.\d+)?)\s*(mL/min(?:/1\.73\s*m2)?)?"),
    ("bilirubin", r"\b(?:total\s+)?bilirubin\b[^\d]{0,18}(\d+(?:\.\d+)?)\s*(mg/dL|umol/L)?"),
    ("alt", r"\b(?:alt|sgpt)\b[^\d]{0,18}(\d+(?:\.\d+)?)\s*(U/L|IU/L)?"),
    ("ast", r"\b(?:ast|sgot)\b[^\d]{0,18}(\d+(?:\.\d+)?)\s*(U/L|IU/L)?"),
    ("cea", r"\bcea\b[^\d]{0,18}(\d+(?:\.\d+)?)\s*(ng/mL|ug/L)?"),
    ("ca_15_3", r"\bca[\s\-]*15[\s\-]*3\b[^\d]{0,18}(\d+(?:\.\d+)?)\s*(U/mL)?"),
    ("ca_125", r"\bca[\s\-]*125\b[^\d]{0,18}(\d+(?:\.\d+)?)\s*(U/mL)?"),
    ("psa", r"\bpsa\b[^\d]{0,18}(\d+(?:\.\d+)?)\s*(ng/mL)?"),
)

_DATE_RE = re.compile(r"\b(20\d{2}[-/]\d{2}[-/]\d{2}|19\d{2}[-/]\d{2}[-/]\d{2})\b")
_MONTH_MAP: Dict[str, int] = {
    "jan": 1, "january": 1, "feb": 2, "february": 2, "mar": 3, "march": 3,
    "apr": 4, "april": 4, "may": 5, "jun": 6, "june": 6, "jul": 7, "july": 7,
    "aug": 8, "august": 8, "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10, "nov": 11, "november": 11, "dec": 12, "december": 12,
}
_DMY_NATURAL_RE = re.compile(
    r"\b(\d{1,2})\s+(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)[,]?\s+(19\d{2}|20\d{2})\b",
    re.IGNORECASE,
)
_MDY_NATURAL_RE = re.compile(
    r"\b(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\s+(\d{1,2})[,]?\s+(19\d{2}|20\d{2})\b",
    re.IGNORECASE,
)
_SURGERY_KW_RE = re.compile(
    r"\b(lumpectomy|mastectomy|wide\s+local\s+excision|breast[- ]conserving\s+surgery|"
    r"hemicolectomy|colectomy|nephrectomy|hepatectomy|lobectomy|pneumonectomy|"
    r"whipple|pancreatectomy|cholecystectomy|hysterectomy|oophorectomy|resection)\b",
    re.IGNORECASE,
)
_ONCOLOGY_KW_RE = re.compile(
    r"\b(adenocarcinoma|carcinoma|cancer|malignancy|metastasis|metastatic|lymphoma|"
    r"sarcoma|melanoma|neoplasm|chemotherapy|radiotherapy|radiation\s+therapy|"
    r"immunotherapy|oncology|lumpectomy|mastectomy)\b",
    re.IGNORECASE,
)
_NEG_CLAUSE_RE = re.compile(r"\b(?:no\s+prior|no\s+history\s+of|without|denies|negative\s+for)\b", re.IGNORECASE)
_DIAM_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(mm|cm)\b", re.IGNORECASE)
_VOL_RE = re.compile(r"(\d+(?:\.\d+)?)\s*(cc|ml)\b", re.IGNORECASE)
_NEG_PRIOR_RE = re.compile(
    r"\b(?:no|without|negative for|absence of|unremarkable|normal|clear)\b", re.IGNORECASE
)
_FINDING_NOUN_RE = re.compile(
    r"\b(?:mass|tumor|lesion|nodule|cyst|calculus|calculi|stone|calcification|effusion|ascites|lymphadenopathy|node|opacity)\b",
    re.IGNORECASE,
)


def scrub_pii_text(text: str) -> str:
    """Redact obvious raw PII (`PatientName`, MRN, PIN, CNIC, phone numbers) from clinical text."""
    s = str(text or "")
    if not s:
        return ""
    s = re.sub(r"(?i)\b(?:patient\s*name|name)\s*[:=]\s*[^\n,;|]+", "PatientName: [REDACTED]", s)
    s = re.sub(r"(?i)\b(?:mrn|medical\s*record(?:\s*no\.?|\s*number)?|pin|patient\s*id)\s*[:=#]?\s*[A-Za-z0-9\-]+", "MRN: [REDACTED]", s)
    s = re.sub(r"(?i)\bcnic\s*[:=#]?\s*[\d\-]+", "CNIC: [REDACTED]", s)
    s = re.sub(r"\b\d{5}-\d{7}-\d\b", "[REDACTED_CNIC]", s)
    s = re.sub(r"(?:\+?92[\s\-]?)?0?3\d{2}[\s\-]?\d{7}\b", "[REDACTED_PHONE]", s)
    s = re.sub(r"\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b", "[REDACTED_PHONE]", s)
    return s.strip()


def extract_normalized_date(text: str) -> Optional[str]:
    """Extract and normalize ISO (`YYYY-MM-DD`), `DD Month YYYY`, or `Month DD, YYYY` dates."""
    s = str(text or "")
    m_iso = _DATE_RE.search(s)
    if m_iso:
        return m_iso.group(1).replace("/", "-")
    m_dmy = _DMY_NATURAL_RE.search(s)
    if m_dmy:
        day = int(m_dmy.group(1))
        mon = _MONTH_MAP.get(m_dmy.group(2).lower())
        yr = int(m_dmy.group(3))
        if mon and 1 <= day <= 31:
            return f"{yr:04d}-{mon:02d}-{day:02d}"
    m_mdy = _MDY_NATURAL_RE.search(s)
    if m_mdy:
        mon = _MONTH_MAP.get(m_mdy.group(1).lower())
        day = int(m_mdy.group(2))
        yr = int(m_mdy.group(3))
        if mon and 1 <= day <= 31:
            return f"{yr:04d}-{mon:02d}-{day:02d}"
    return None


def extract_surgeries_and_oncology_from_text(
    text: str,
) -> Tuple[List[Dict[str, Any]], List[str]]:
    """Deterministically extract non-negated surgical procedures and oncology history from free text."""
    surgeries: List[Dict[str, Any]] = []
    oncology: List[str] = []
    scrubbed = scrub_pii_text(text)
    if not scrubbed:
        return surgeries, oncology

    clauses = [c.strip(" .") for c in re.split(r"[;\n]+|(?<=[.!?])\s+", scrubbed) if c.strip(" .")]
    for cl in clauses:
        if _NEG_CLAUSE_RE.search(cl):
            continue
        m_sx = _SURGERY_KW_RE.search(cl)
        if m_sx:
            surgeries.append(
                {
                    "procedure": cl,
                    "procedure_type": m_sx.group(1).lower(),
                    "date": extract_normalized_date(cl),
                    "laterality": normalize_laterality(cl),
                }
            )
        if _ONCOLOGY_KW_RE.search(cl):
            oncology.append(cl)
    return surgeries, oncology


def extract_labs_from_text(text: str) -> Tuple[Dict[str, Dict[str, Any]], bool]:
    """Deterministically extract key oncology/renal laboratory markers and `renal_risk_flag`."""
    labs: Dict[str, Dict[str, Any]] = {}
    cleaned = str(text or "")
    for key, pat in _LAB_PATTERNS:
        m = re.search(pat, cleaned, flags=re.IGNORECASE)
        if m:
            try:
                val = float(m.group(1))
            except ValueError:
                continue
            unit = (m.group(2) or "").strip()
            labs[key] = {"value": val, "unit": unit}

    egfr = labs.get("egfr", {}).get("value")
    creat = labs.get("creatinine", {}).get("value")
    renal_risk = bool(
        (egfr is not None and float(egfr) < 45.0)
        or (creat is not None and float(creat) > 1.5)
    )
    return labs, renal_risk


def read_text_or_pdf_lazy(file_path: Union[str, Path]) -> Tuple[str, Optional[UnableToAssessFlag]]:
    """
    Read UTF-8 text files directly or lazily import `pypdf`/`pdfplumber` strictly for `.pdf`.
    Degrades cleanly to `UnableToAssessFlag` when PDF parsing libraries are unavailable.
    """
    p = Path(file_path)
    if not p.is_file():
        flag = UnableToAssessFlag(
            region="abdomen",
            reason_code="MODEL_WEIGHTS_UNAVAILABLE",
            detail=f"Context file not found: {p.name}",
            affected_findings=("clinical_context_file",),
        )
        return "", flag

    if p.suffix.lower() != ".pdf":
        return p.read_text(encoding="utf-8", errors="ignore"), None

    try:
        import pypdf  # type: ignore

        reader = pypdf.PdfReader(str(p))
        pages = [pg.extract_text() or "" for pg in reader.pages]
        return "\n".join(pages), None
    except ImportError:
        pass
    except Exception as exc:
        return "", UnableToAssessFlag(
            region="abdomen",
            reason_code="MODEL_WEIGHTS_UNAVAILABLE",
            detail=f"Failed to parse PDF '{p.name}' via pypdf ({type(exc).__name__}).",
            affected_findings=("clinical_context_pdf",),
        )

    try:
        import pdfplumber  # type: ignore

        with pdfplumber.open(str(p)) as pdf:
            pages = [pg.extract_text() or "" for pg in pdf.pages]
        return "\n".join(pages), None
    except ImportError:
        return "", UnableToAssessFlag(
            region="abdomen",
            reason_code="MODEL_WEIGHTS_UNAVAILABLE",
            detail="PDF parser library (`pypdf`/`pdfplumber`) unavailable; lab/prior PDF text could not be extracted.",
            affected_findings=("clinical_context_pdf",),
            mitigation_note="Install `pypdf` or supply plain-text/FHIR JSON context.",
        )


def parse_fhir_bundle(fhir_input: Union[str, Path, Dict[str, Any]]) -> Dict[str, Any]:
    """
    Parse FHIR R4 `Bundle` (or single resource) into PII-scrubbed oncology history,
    surgeries (with laterality & date), labs, and prior report texts.
    Explicitly drops `Patient` identifying fields.
    """
    if isinstance(fhir_input, dict):
        data = fhir_input
    else:
        data = json.loads(Path(fhir_input).read_text(encoding="utf-8"))

    resources: List[Dict[str, Any]] = []
    if data.get("resourceType") == "Bundle":
        for ent in data.get("entry") or []:
            res = ent.get("resource") if isinstance(ent, dict) else None
            if isinstance(res, dict):
                resources.append(res)
    elif isinstance(data, dict):
        resources.append(data)

    oncology_history: List[str] = []
    prior_surgeries: List[Dict[str, Any]] = []
    labs: Dict[str, Dict[str, Any]] = {}
    prior_report_texts: List[str] = []
    prior_study_date: Optional[str] = None

    for res in resources:
        rtype = str(res.get("resourceType") or "")
        if rtype == "Patient":
            # Explicitly ignore name, identifier, telecom, address, birthDate (PII protection)
            continue
        if rtype == "Condition":
            code = res.get("code") or {}
            txt = str(code.get("text") or "").strip()
            if not txt:
                codings = code.get("coding") or []
                if codings and isinstance(codings[0], dict):
                    txt = str(codings[0].get("display") or "").strip()
            if txt:
                oncology_history.append(scrub_pii_text(txt))
        elif rtype == "Procedure":
            code = res.get("code") or {}
            txt = str(code.get("text") or "").strip()
            if not txt:
                codings = code.get("coding") or []
                if codings and isinstance(codings[0], dict):
                    txt = str(codings[0].get("display") or "").strip()
            dt = str(res.get("performedDateTime") or "")[:10] or None
            if txt:
                prior_surgeries.append(
                    {
                        "procedure": scrub_pii_text(txt),
                        "date": dt,
                        "laterality": normalize_laterality(txt),
                    }
                )
        elif rtype == "Observation":
            code = res.get("code") or {}
            label = str(code.get("text") or "")
            if not label:
                codings = code.get("coding") or []
                if codings and isinstance(codings[0], dict):
                    label = str(codings[0].get("display") or "")
            vq = res.get("valueQuantity") or {}
            if vq.get("value") is not None:
                obs_labs, _ = extract_labs_from_text(f"{label} {vq.get('value')} {vq.get('unit', '')}")
                labs.update(obs_labs)
        elif rtype == "DiagnosticReport":
            conc = str(res.get("conclusion") or "").strip()
            dt = str(res.get("effectiveDateTime") or res.get("issued") or "")[:10] or None
            if dt and prior_study_date is None:
                prior_study_date = dt
            if conc:
                prior_report_texts.append(scrub_pii_text(conc))

    egfr = labs.get("egfr", {}).get("value")
    creat = labs.get("creatinine", {}).get("value")
    renal_risk = bool(
        (egfr is not None and float(egfr) < 45.0)
        or (creat is not None and float(creat) > 1.5)
    )
    return {
        "oncology_history": oncology_history,
        "prior_surgeries": prior_surgeries,
        "labs": labs,
        "renal_risk_flag": renal_risk,
        "prior_report_texts": prior_report_texts,
        "prior_study_date": prior_study_date,
    }


def parse_prior_report_findings(
    report_text: str,
    study_date: Optional[str] = None,
) -> Tuple[Optional[str], List[FindingAttributeRecord]]:
    """Decompose prior radiology report prose into structured `FindingAttributeRecord` slots."""
    scrubbed = scrub_pii_text(report_text)
    if not scrubbed:
        return study_date, []

    eff_date = study_date
    if eff_date is None:
        eff_date = extract_normalized_date(scrubbed)

    records: List[FindingAttributeRecord] = []
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", scrubbed) if s.strip()]
    idx = 0
    for sent in sentences:
        # Scrub secondary negated clauses BEFORE finding/organ/laterality extraction so
        # "Left lung 8.0 mm nodule, no right pleural effusion." keeps the left nodule cleanly.
        pos_clause = re.sub(
            r"\b(?:no|without|negative for|absence of|free of)\s+[^.,;]+",
            " ",
            sent,
            flags=re.IGNORECASE,
        ).strip(" ,.;:")
        if not pos_clause or not _FINDING_NOUN_RE.search(pos_clause):
            continue
        if re.search(r"\b(?:unremarkable|normal|clear)\b", pos_clause, flags=re.IGNORECASE) and not _DIAM_RE.search(pos_clause):
            continue
        org = normalize_organ_compartment(pos_clause)
        lat = normalize_laterality(pos_clause)
        cat = normalize_finding_category(pos_clause)
        if org == "unspecified" and cat == "unspecified":
            continue

        diam_mm: Optional[float] = None
        m_d = _DIAM_RE.search(pos_clause)
        if m_d:
            val = float(m_d.group(1))
            diam_mm = round(val * 10.0 if m_d.group(2).lower() == "cm" else val, 2)

        vol_cc: Optional[float] = None
        m_v = _VOL_RE.search(pos_clause)
        if m_v:
            vol_cc = round(float(m_v.group(1)), 3)

        idx += 1
        records.append(
            FindingAttributeRecord(
                finding_id=f"prior_{idx:02d}",
                organ=org,
                subregion_lobe=pos_clause[:80].lower(),
                laterality=lat,
                finding_category=cat,
                morphology_attenuation="prior_report_text",
                max_diameter_mm=diam_mm,
                volume_cc=vol_cc,
                certainty_status="PRIOR_REPORT",
                polarity="present",
                study_date=eff_date,
                source="prior_report_text",
            )
        )
    return eff_date, records


def ingest_clinical_context(
    indication: str = "",
    fhir_json_path: Optional[Union[str, Path]] = None,
    lab_pdf_path: Optional[Union[str, Path]] = None,
    prior_report_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    """
    Aggregate PII-scrubbed clinical context from indication, FHIR JSON, lab PDF/text,
    and prior radiology report text/PDF using deterministic parsers first.
    """
    source_types: List[str] = []
    unable_flags: List[Dict[str, Any]] = []
    oncology_history: List[str] = []
    prior_surgeries: List[Dict[str, Any]] = []
    labs: Dict[str, Dict[str, Any]] = {}
    prior_report_findings: List[FindingAttributeRecord] = []
    prior_study_date: Optional[str] = None
    renal_risk_flag = False

    ind_scrubbed = scrub_pii_text(indication)
    if ind_scrubbed:
        source_types.append("indication_text")
        ind_labs, ind_renal = extract_labs_from_text(ind_scrubbed)
        labs.update(ind_labs)
        renal_risk_flag = renal_risk_flag or ind_renal
        ind_sx, ind_onc = extract_surgeries_and_oncology_from_text(ind_scrubbed)
        prior_surgeries.extend(ind_sx)
        oncology_history.extend(ind_onc)

    if fhir_json_path is not None:
        fhir_p = Path(fhir_json_path)
        if fhir_p.is_file():
            fh = parse_fhir_bundle(fhir_p)
            source_types.append("fhir_json")
            oncology_history.extend(fh["oncology_history"])
            prior_surgeries.extend(fh["prior_surgeries"])
            labs.update(fh["labs"])
            renal_risk_flag = renal_risk_flag or bool(fh["renal_risk_flag"])
            if fh["prior_study_date"]:
                prior_study_date = fh["prior_study_date"]
            for ptxt in fh["prior_report_texts"]:
                pdt, recs = parse_prior_report_findings(ptxt, study_date=prior_study_date)
                if pdt and not prior_study_date:
                    prior_study_date = pdt
                prior_report_findings.extend(recs)
        else:
            unable_flags.append(
                UnableToAssessFlag(
                    region="abdomen",
                    reason_code="MODEL_WEIGHTS_UNAVAILABLE",
                    detail=f"FHIR context file not found: {fhir_p.name}",
                    affected_findings=("clinical_context_fhir",),
                ).to_dict()
            )

    if lab_pdf_path is not None:
        l_txt, l_flag = read_text_or_pdf_lazy(lab_pdf_path)
        if l_flag is not None:
            unable_flags.append(l_flag.to_dict())
        elif l_txt:
            source_types.append("lab_report")
            l_labs, l_renal = extract_labs_from_text(scrub_pii_text(l_txt))
            labs.update(l_labs)
            renal_risk_flag = renal_risk_flag or l_renal

    if prior_report_path is not None:
        p_txt, p_flag = read_text_or_pdf_lazy(prior_report_path)
        if p_flag is not None:
            unable_flags.append(p_flag.to_dict())
        elif p_txt:
            source_types.append("prior_report")
            p_sx, p_onc = extract_surgeries_and_oncology_from_text(p_txt)
            prior_surgeries.extend(p_sx)
            oncology_history.extend(p_onc)
            pdt, recs = parse_prior_report_findings(p_txt, study_date=prior_study_date)
            if pdt and not prior_study_date:
                prior_study_date = pdt
            prior_report_findings.extend(recs)

    # Deduplicate prior_surgeries and oncology_history while preserving order
    dedup_sx: List[Dict[str, Any]] = []
    seen_sx = set()
    for s in prior_surgeries:
        key = (str(s.get("procedure") or "").lower(), str(s.get("date") or ""), str(s.get("laterality") or ""))
        if key not in seen_sx:
            seen_sx.add(key)
            dedup_sx.append(s)
    prior_surgeries = dedup_sx

    dedup_onc: List[str] = []
    seen_onc = set()
    for o in oncology_history:
        ok = str(o).strip().lower()
        if ok and ok not in seen_onc:
            seen_onc.add(ok)
            dedup_onc.append(o)
    oncology_history = dedup_onc

    combined_ctx_txt = " ".join(
        [ind_scrubbed]
        + oncology_history
        + [str(s.get("procedure") or "") for s in prior_surgeries]
    ).lower()
    breast_oncology_detected = any(
        k in combined_ctx_txt for k in ("breast", "lumpectomy", "mastectomy", "ca 15-3", "ca15-3", "ca-15-3")
    )

    prompt_bits: List[str] = []
    if ind_scrubbed:
        prompt_bits.append(f"Indication: {ind_scrubbed}")
    if oncology_history:
        prompt_bits.append(f"Oncology history: {'; '.join(oncology_history[:4])}")
    if prior_surgeries:
        sx = [
            f"{s.get('procedure')} (laterality={s.get('laterality') or 'unspecified'}, date={s.get('date') or 'date n/a'})"
            for s in prior_surgeries[:3]
        ]
        prompt_bits.append(f"Prior surgery: {'; '.join(sx)}")
    if labs:
        lb_s = ", ".join(f"{k}={v['value']}{(' ' + v['unit']) if v.get('unit') else ''}" for k, v in sorted(labs.items()))
        prompt_bits.append(f"Labs: {lb_s}")
    if renal_risk_flag:
        prompt_bits.append("RENAL_RISK_FLAG=True (reduced eGFR / elevated creatinine)")

    return {
        "schema_version": "4.1.0",
        "indication_scrubbed": ind_scrubbed,
        "oncology_history": oncology_history,
        "prior_surgeries": prior_surgeries,
        "labs": labs,
        "renal_risk_flag": renal_risk_flag,
        "breast_oncology_detected": breast_oncology_detected,
        "prior_study_date": prior_study_date,
        "prior_report_findings": [r.to_dict() for r in prior_report_findings],
        "source_types": source_types,
        "unable_to_assess": unable_flags,
        "vlm_prompt_context": " | ".join(prompt_bits),
    }
