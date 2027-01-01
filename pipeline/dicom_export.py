"""
Standardized Clinical Export: DICOM-SEG & DICOM SR (`pipeline/dicom_export.py`, v3.0).

Converts 3D organ/lesion masks and structured AI draft reports into standards-compliant
DICOM Segmentation (`Modality='SEG'`) and DICOM Structured Report (`Modality='SR'`)
artifacts ready for OHIF Viewer, 3D Slicer, MONAI Label, and Orthanc STOW-RS upload.

Includes strict schema validators + manifest fallback so CPU-only test environments
without `highdicom` / `pydicom` validate contracts cleanly without crashing.
"""

from __future__ import annotations

import importlib.util
import json
import uuid
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple


BASIC_TEXT_SR_SOP_CLASS_UID = "1.2.840.10008.5.1.4.1.1.88.11"
COMPREHENSIVE_SR_SOP_CLASS_UID = "1.2.840.10008.5.1.4.1.1.88.33"
DICOM_SEG_SOP_CLASS_UID = "1.2.840.10008.5.1.4.1.1.66.4"

MANDATORY_SAMD_SR_DISCLAIMER = (
    "AI DECISION-SUPPORT DRAFT — FOR QUALIFIED RADIOLOGIST REVIEW & SIGN-OFF ONLY. "
    "Not cleared for autonomous clinical diagnosis."
)


@dataclass(frozen=True)
class DicomExportResult:
    """Summary of exported DICOM-SEG and DICOM-SR artifacts and optional PACS push."""

    dicom_seg_path: Optional[str]
    dicom_sr_path: Optional[str]
    seg_status: str
    sr_status: str
    referenced_study_uid: Optional[str]
    referenced_series_uid: Optional[str]
    segments_exported: List[str]
    stow_uploaded: bool = False
    stow_response: Optional[Dict[str, Any]] = None
    schema_summary: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)


def _generate_uid(prefix: str = "2.25.") -> str:
    return prefix + str(uuid.uuid4().int)


def build_dicom_seg_metadata(
    segments_spec: Sequence[Dict[str, Any]],
    study_uid: Optional[str] = None,
    series_uid: Optional[str] = None,
    frame_of_reference_uid: Optional[str] = None,
    referenced_sop_instance_uids: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """
    Build a validated DICOM-SEG metadata dictionary matching PS3.3 Segmentation IOD,
    including `ReferencedSeriesSequence` and `SegmentSequence` so OHIF & MONAI Label
    bind segmentation overlays accurately to the source CT series.
    """
    s_uid = str(study_uid or _generate_uid())
    ser_uid = str(series_uid or _generate_uid())
    for_uid = str(frame_of_reference_uid or _generate_uid())
    ref_instances = [
        {"ReferencedSOPClassUID": "1.2.840.10008.5.1.4.1.1.2", "ReferencedSOPInstanceUID": str(u)}
        for u in (referenced_sop_instance_uids or [])
        if str(u).strip()
    ]

    segment_seq: List[Dict[str, Any]] = []
    for idx, seg in enumerate(segments_spec, start=1):
        label = str(seg.get("label") or seg.get("name") or f"Segment_{idx}").strip()
        is_lesion = bool(seg.get("is_lesion", False))
        rgb = seg.get("rgb") or ([250, 204, 21] if is_lesion else [220, 38, 38])
        segment_seq.append(
            {
                "SegmentNumber": int(seg.get("segment_number", idx)),
                "SegmentLabel": label[:64],
                "SegmentAlgorithmType": "AUTOMATIC",
                "SegmentAlgorithmName": str(seg.get("algorithm_name", "RadiologyCopilot-v3.0"))[:64],
                "SegmentedPropertyCategoryCodeSequence": [
                    {
                        "CodeValue": "49755003" if is_lesion else "123037004",
                        "CodingSchemeDesignator": "SCT",
                        "CodeMeaning": "Morphologically Altered Structure" if is_lesion else "Anatomical Structure",
                    }
                ],
                "SegmentedPropertyTypeCodeSequence": [
                    {
                        "CodeValue": "108369006" if is_lesion else "113343008",
                        "CodingSchemeDesignator": "SCT",
                        "CodeMeaning": label[:64],
                    }
                ],
                "AnatomicRegionSequence": [
                    {
                        "CodeValue": "113343008",
                        "CodingSchemeDesignator": "SCT",
                        "CodeMeaning": str(seg.get("anatomic_region", label))[:64],
                    }
                ],
                "RecommendedDisplayCIELabValue": [int(c) for c in rgb[:3]],
            }
        )

    payload = {
        "SOPClassUID": DICOM_SEG_SOP_CLASS_UID,
        "SOPInstanceUID": _generate_uid(),
        "Modality": "SEG",
        "StudyInstanceUID": s_uid,
        "SeriesInstanceUID": _generate_uid(),
        "FrameOfReferenceUID": for_uid,
        "SegmentationType": "BINARY",
        "ContentLabel": "AI_CT_SEGMENTATION",
        "ContentDescription": "Automated CT Organ and Lesion Segmentation Draft",
        "SeriesDescription": "Radiology Co-Pilot v3.0 AI SEG",
        "ReferencedSeriesSequence": [
            {
                "SeriesInstanceUID": ser_uid,
                "ReferencedInstanceSequence": ref_instances,
            }
        ],
        "SegmentSequence": segment_seq,
    }
    return validate_dicom_seg_schema(payload)


def validate_dicom_seg_schema(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Validate essential DICOM-SEG tags and sequences; raises ValueError if invalid."""
    if str(payload.get("Modality")) != "SEG":
        raise ValueError(f"Invalid DICOM-SEG Modality: {payload.get('Modality')!r}")
    if str(payload.get("SOPClassUID")) != DICOM_SEG_SOP_CLASS_UID:
        raise ValueError(f"Invalid DICOM-SEG SOPClassUID: {payload.get('SOPClassUID')!r}")
    if not payload.get("StudyInstanceUID"):
        raise ValueError("DICOM-SEG missing StudyInstanceUID.")
    ref_series = payload.get("ReferencedSeriesSequence")
    if not isinstance(ref_series, list) or not ref_series or not ref_series[0].get("SeriesInstanceUID"):
        raise ValueError("DICOM-SEG missing valid ReferencedSeriesSequence[0].SeriesInstanceUID.")
    segs = payload.get("SegmentSequence")
    if not isinstance(segs, list) or not segs:
        raise ValueError("DICOM-SEG must contain at least one entry in SegmentSequence.")
    for item in segs:
        if int(item.get("SegmentNumber", 0)) < 1 or not str(item.get("SegmentLabel", "")).strip():
            raise ValueError(f"Invalid SegmentSequence entry: {item}")
        if not item.get("AnatomicRegionSequence"):
            raise ValueError(f"SegmentSequence '{item.get('SegmentLabel')}' missing AnatomicRegionSequence.")
    return payload


def build_dicom_sr_payload(
    report: Dict[str, Any],
    consensus: Optional[Dict[str, Any]] = None,
    study_metadata: Optional[Dict[str, Any]] = None,
    stage4_classifications: Optional[Dict[str, Any]] = None,
    comprehensive: bool = True,
) -> Dict[str, Any]:
    """
    Build a validated DICOM Structured Report (SR) payload summarizing measurements,
    consensus tier, Stage 4 classifications, and draft impression.
    """
    meta = study_metadata if isinstance(study_metadata, dict) else {}
    cons = consensus if isinstance(consensus, dict) else {}
    inter = cons.get("inter_model_agreement", {}) if isinstance(cons.get("inter_model_agreement"), dict) else {}

    study_uid = str(meta.get("study_instance_uid") or meta.get("StudyInstanceUID") or _generate_uid())
    ref_series_uid = str(meta.get("series_instance_uid") or meta.get("SeriesInstanceUID") or _generate_uid())
    agreement_state = str(inter.get("overall_agreement_state") or "NOT_EVALUATED")
    now_dt = datetime.now(timezone.utc)

    content_items: List[Dict[str, Any]] = [
        {
            "RelationshipType": "CONTAINS",
            "ValueType": "TEXT",
            "ConceptNameCodeMeaning": "Clinical Governance Disclaimer",
            "TextValue": MANDATORY_SAMD_SR_DISCLAIMER,
        },
        {
            "RelationshipType": "CONTAINS",
            "ValueType": "TEXT",
            "ConceptNameCodeMeaning": "Multi-Model Consensus Tier",
            "TextValue": agreement_state,
        },
        {
            "RelationshipType": "CONTAINS",
            "ValueType": "TEXT",
            "ConceptNameCodeMeaning": "Technique",
            "TextValue": str(report.get("technique") or ""),
        },
        {
            "RelationshipType": "CONTAINS",
            "ValueType": "TEXT",
            "ConceptNameCodeMeaning": "Findings",
            "TextValue": str(report.get("findings") or ""),
        },
    ]

    for org_line in report.get("organ_measurements", []) or []:
        content_items.append(
            {
                "RelationshipType": "CONTAINS",
                "ValueType": "TEXT",
                "ConceptNameCodeMeaning": "Organ Measurement",
                "TextValue": str(org_line),
            }
        )

    for idx, p_item in enumerate(report.get("pathology_findings", []) or [], start=1):
        if isinstance(p_item, dict):
            summary_txt = (
                f"{p_item.get('finding_name') or p_item.get('finding')} | "
                f"Loc: {p_item.get('anatomical_location')} | "
                f"Vol: {p_item.get('volume_cc')} cc | "
                f"MaxDiam: {p_item.get('max_3d_diameter_mm')} mm | "
                f"MeanHU: {p_item.get('mean_hu')} | "
                f"Tier: {p_item.get('consensus_tier')}"
            )
        else:
            summary_txt = str(p_item)
        content_items.append(
            {
                "RelationshipType": "CONTAINS",
                "ValueType": "TEXT",
                "ConceptNameCodeMeaning": f"Pathology Finding {idx}",
                "TextValue": summary_txt,
            }
        )

    if stage4_classifications and isinstance(stage4_classifications, dict):
        for clf in stage4_classifications.get("classified_findings", []) or []:
            if isinstance(clf, dict):
                content_items.append(
                    {
                        "RelationshipType": "CONTAINS",
                        "ValueType": "TEXT",
                        "ConceptNameCodeMeaning": "Stage 4 Lesion Classification",
                        "TextValue": (
                            f"{clf.get('finding_name')}: category={clf.get('lesion_category')}, "
                            f"tier={clf.get('consensus_tier')}, subregion={clf.get('subregion_location')}"
                        ),
                    }
                )

    imp_lines = report.get("impression") or []
    imp_text = "\n".join(str(x) for x in imp_lines) if isinstance(imp_lines, list) else str(imp_lines)
    content_items.append(
        {
            "RelationshipType": "CONTAINS",
            "ValueType": "TEXT",
            "ConceptNameCodeMeaning": "Draft Impression",
            "TextValue": imp_text,
        }
    )

    payload = {
        "SOPClassUID": COMPREHENSIVE_SR_SOP_CLASS_UID if comprehensive else BASIC_TEXT_SR_SOP_CLASS_UID,
        "SOPInstanceUID": _generate_uid(),
        "Modality": "SR",
        "StudyInstanceUID": study_uid,
        "SeriesInstanceUID": _generate_uid(),
        "ReferencedSeriesUID": ref_series_uid,
        "ContentDate": now_dt.strftime("%Y%m%d"),
        "ContentTime": now_dt.strftime("%H%M%S"),
        "SeriesDescription": "Radiology Co-Pilot v3.0 AI Draft SR",
        "CompletionFlag": "PARTIAL",
        "VerificationFlag": "UNVERIFIED",
        "RadiologistSignoffRequired": True,
        "ContentSequence": content_items,
    }
    return validate_dicom_sr_schema(payload)


def validate_dicom_sr_schema(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Validate essential DICOM SR schema fields and clinical governance flags."""
    if str(payload.get("Modality")) != "SR":
        raise ValueError(f"Invalid DICOM-SR Modality: {payload.get('Modality')!r}")
    if str(payload.get("SOPClassUID")) not in {BASIC_TEXT_SR_SOP_CLASS_UID, COMPREHENSIVE_SR_SOP_CLASS_UID}:
        raise ValueError(f"Unsupported DICOM-SR SOPClassUID: {payload.get('SOPClassUID')!r}")
    if not payload.get("StudyInstanceUID"):
        raise ValueError("DICOM-SR missing StudyInstanceUID.")
    if str(payload.get("VerificationFlag")) != "UNVERIFIED":
        raise ValueError("AI draft DICOM-SR must set VerificationFlag='UNVERIFIED'.")
    seq = payload.get("ContentSequence")
    if not isinstance(seq, list) or not seq:
        raise ValueError("DICOM-SR missing ContentSequence items.")
    has_impression = any(
        "impression" in str(item.get("ConceptNameCodeMeaning", "")).lower()
        for item in seq
        if isinstance(item, dict)
    )
    if not has_impression:
        raise ValueError("DICOM-SR ContentSequence must include a Draft Impression item.")
    return payload


def export_masks_to_dicom_seg(
    masks_xyz: Dict[str, Any],
    source_dicom_dir: Optional[str | Path],
    output_path: str | Path,
    study_metadata: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[str], str, Dict[str, Any]]:
    """
    Convert binary 3D organ/lesion masks into a DICOM-SEG `.dcm` file using `highdicom`
    and `pydicom` when source DICOM slices and libraries exist. Always generates and
    validates DICOM-SEG metadata (saved to `<output>.seg_manifest.json` as fallback).
    """
    out_p = Path(output_path).expanduser().resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    meta = study_metadata if isinstance(study_metadata, dict) else {}

    segments_spec = [
        {
            "segment_number": idx,
            "label": name,
            "is_lesion": any(
                k in name.lower()
                for k in ("tumor", "cyst", "stone", "calcif", "lesion", "ascites", "effusion", "nodule")
            ),
        }
        for idx, (name, mask) in enumerate(masks_xyz.items(), start=1)
        if mask is not None
    ]
    if not segments_spec:
        return None, "SKIPPED_NO_NONEMPTY_MASKS", {}

    has_hd = importlib.util.find_spec("highdicom") is not None
    has_pd = importlib.util.find_spec("pydicom") is not None
    src_dir = Path(source_dicom_dir).expanduser().resolve() if source_dicom_dir else None
    dcm_files = sorted(src_dir.glob("*.dcm")) if (src_dir is not None and src_dir.is_dir()) else []

    if has_hd and has_pd and dcm_files:
        try:
            import highdicom as hd
            import numpy as np
            import pydicom

            source_images = [pydicom.dcmread(str(fp)) for fp in dcm_files]
            source_images.sort(
                key=lambda ds: float(getattr(ds, "ImagePositionPatient", [0, 0, getattr(ds, "InstanceNumber", 0)])[2])
            )
            study_uid = str(getattr(source_images[0], "StudyInstanceUID", meta.get("study_instance_uid") or _generate_uid()))
            series_uid = str(getattr(source_images[0], "SeriesInstanceUID", meta.get("series_instance_uid") or _generate_uid()))
            for_uid = str(getattr(source_images[0], "FrameOfReferenceUID", _generate_uid()))
            ref_sops = [str(getattr(ds, "SOPInstanceUID", "")) for ds in source_images]

            seg_meta = build_dicom_seg_metadata(
                segments_spec=segments_spec,
                study_uid=study_uid,
                series_uid=series_uid,
                frame_of_reference_uid=for_uid,
                referenced_sop_instance_uids=ref_sops,
            )

            mask_stack: List[Any] = []
            seg_descriptions: List[Any] = []
            for idx, (seg_name, raw_mask) in enumerate(masks_xyz.items(), start=1):
                if raw_mask is None:
                    continue
                arr = np.asarray(raw_mask) > 0
                if arr.ndim != 3:
                    continue
                # Convert RAS (X, Y, Z) to DICOM frame order (Z, Y, X)
                arr_zyx = np.transpose(arr, (2, 1, 0)).astype(np.uint8)
                mask_stack.append(arr_zyx)
                spec_i = segments_spec[len(mask_stack) - 1]
                cat = spec_i["SegmentedPropertyCategoryCodeSequence"][0]
                typ = spec_i["SegmentedPropertyTypeCodeSequence"][0]
                seg_descriptions.append(
                    hd.seg.SegmentDescription(
                        segment_number=len(mask_stack),
                        segment_label=seg_name[:64],
                        segmented_property_category=hd.sr.CodedValue(
                            value=cat["CodeValue"],
                            scheme_designator=cat["CodingSchemeDesignator"],
                            meaning=cat["CodeMeaning"],
                        ),
                        segmented_property_type=hd.sr.CodedValue(
                            value=typ["CodeValue"],
                            scheme_designator=typ["CodingSchemeDesignator"],
                            meaning=typ["CodeMeaning"],
                        ),
                        algorithm_type=hd.seg.SegmentAlgorithmTypeValues.AUTOMATIC,
                        algorithm_identification=hd.AlgorithmIdentificationSequence(
                            name="RadiologyCopilot-v3.0",
                            family=hd.sr.CodedValue("123109", "DCM", "Artificial Intelligence"),
                            version="3.0.0",
                        ),
                    )
                )

            if mask_stack:
                stacked = np.stack(mask_stack, axis=-1) if len(mask_stack) > 1 else mask_stack[0]
                seg_ds = hd.seg.Segmentation(
                    source_images=source_images,
                    pixel_array=stacked,
                    segmentation_type=hd.seg.SegmentationTypeValues.BINARY,
                    segment_descriptions=seg_descriptions,
                    series_instance_uid=seg_meta["SeriesInstanceUID"],
                    series_number=9001,
                    sop_instance_uid=seg_meta["SOPInstanceUID"],
                    instance_number=1,
                    manufacturer="RadiologyCopilot",
                    manufacturer_model_name="RadiologyCopilot-v3.0",
                    software_versions="3.0.0",
                    device_serial_number="RAD-COPILOT-V3",
                )
                seg_ds.save_as(str(out_p))
                return str(out_p), "GENERATED_DICOM_SEG", seg_meta
        except Exception as exc:
            seg_meta = build_dicom_seg_metadata(
                segments_spec=segments_spec,
                study_uid=meta.get("study_instance_uid"),
                series_uid=meta.get("series_instance_uid"),
            )
            manifest_path = out_p.with_suffix(".seg_manifest.json")
            manifest_path.write_text(json.dumps(seg_meta, indent=2), encoding="utf-8")
            return str(manifest_path), f"FALLBACK_MANIFEST ({type(exc).__name__})", seg_meta

    seg_meta = build_dicom_seg_metadata(
        segments_spec=segments_spec,
        study_uid=meta.get("study_instance_uid"),
        series_uid=meta.get("series_instance_uid"),
    )
    manifest_path = out_p.with_suffix(".seg_manifest.json")
    manifest_path.write_text(json.dumps(seg_meta, indent=2), encoding="utf-8")
    return str(manifest_path), "SKIPPED_MISSING_DEPS_OR_SOURCE_DICOM", seg_meta


def export_report_to_dicom_sr(
    report: Dict[str, Any],
    consensus: Optional[Dict[str, Any]],
    study_metadata: Optional[Dict[str, Any]],
    output_path: str | Path,
    source_dicom_dir: Optional[str | Path] = None,
    stage4_classifications: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[str], str, Dict[str, Any]]:
    """
    Generate a validated DICOM Structured Report (`Modality='SR'`, `VerificationFlag='UNVERIFIED'`).
    Writes a real `.dcm` SR object when `pydicom` is installed, and falls back to a validated
    `.sr_manifest.json` otherwise.
    """
    out_p = Path(output_path).expanduser().resolve()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    sr_payload = build_dicom_sr_payload(
        report=report,
        consensus=consensus,
        study_metadata=study_metadata,
        stage4_classifications=stage4_classifications,
    )

    if importlib.util.find_spec("pydicom") is not None:
        try:
            import pydicom
            from pydicom.dataset import Dataset, FileDataset, FileMetaDataset
            from pydicom.sequence import Sequence as DicomSequence
            from pydicom.uid import ExplicitVRLittleEndian

            file_meta = FileMetaDataset()
            file_meta.MediaStorageSOPClassUID = sr_payload["SOPClassUID"]
            file_meta.MediaStorageSOPInstanceUID = sr_payload["SOPInstanceUID"]
            file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
            file_meta.ImplementationClassUID = "1.2.826.0.1.3680043.8.498.1"

            ds = FileDataset(str(out_p), {}, file_meta=file_meta, preamble=b"\0" * 128)
            ds.SOPClassUID = sr_payload["SOPClassUID"]
            ds.SOPInstanceUID = sr_payload["SOPInstanceUID"]
            ds.Modality = "SR"
            ds.StudyInstanceUID = sr_payload["StudyInstanceUID"]
            ds.SeriesInstanceUID = sr_payload["SeriesInstanceUID"]
            ds.SeriesDescription = sr_payload["SeriesDescription"]
            ds.SeriesNumber = 9002
            ds.InstanceNumber = 1
            ds.ContentDate = sr_payload["ContentDate"]
            ds.ContentTime = sr_payload["ContentTime"]
            ds.CompletionFlag = sr_payload["CompletionFlag"]
            ds.VerificationFlag = sr_payload["VerificationFlag"]
            ds.ValueType = "CONTAINER"

            if source_dicom_dir and Path(source_dicom_dir).is_dir():
                first_dcm = next(Path(source_dicom_dir).glob("*.dcm"), None)
                if first_dcm is not None:
                    ref_ds = pydicom.dcmread(str(first_dcm), stop_before_pixels=True)
                    ds.StudyInstanceUID = getattr(ref_ds, "StudyInstanceUID", ds.StudyInstanceUID)
                    ds.PatientID = getattr(ref_ds, "PatientID", "ANONYMIZED")
                    ds.PatientName = getattr(ref_ds, "PatientName", "ANONYMIZED")

            seq_items: List[Dataset] = []
            for item in sr_payload["ContentSequence"]:
                el = Dataset()
                el.RelationshipType = item["RelationshipType"]
                el.ValueType = "TEXT"
                concept = Dataset()
                concept.CodeValue = "RADCOPILOT"
                concept.CodingSchemeDesignator = "99RADCOPILOT"
                concept.CodeMeaning = str(item["ConceptNameCodeMeaning"])[:64]
                el.ConceptNameCodeSequence = DicomSequence([concept])
                el.TextValue = str(item["TextValue"])[:10240]
                seq_items.append(el)
            ds.ContentSequence = DicomSequence(seq_items)
            ds.save_as(str(out_p), write_like_original=False)
            return str(out_p), "GENERATED_DICOM_SR", sr_payload
        except Exception as exc:
            manifest_path = out_p.with_suffix(".sr_manifest.json")
            manifest_path.write_text(json.dumps(sr_payload, indent=2), encoding="utf-8")
            return str(manifest_path), f"FALLBACK_MANIFEST ({type(exc).__name__})", sr_payload

    manifest_path = out_p.with_suffix(".sr_manifest.json")
    manifest_path.write_text(json.dumps(sr_payload, indent=2), encoding="utf-8")
    return str(manifest_path), "MANIFEST_ONLY_NO_PYDICOM", sr_payload


def push_clinical_exports_to_orthanc(
    pacs_client: Any,
    export_result: DicomExportResult,
) -> DicomExportResult:
    """Upload generated `.dcm` SEG and SR instances back to Orthanc via STOW-RS."""
    to_push: List[str] = []
    for cand in (export_result.dicom_seg_path, export_result.dicom_sr_path):
        if cand and str(cand).lower().endswith(".dcm") and Path(cand).is_file():
            to_push.append(str(cand))

    if not to_push:
        return DicomExportResult(
            dicom_seg_path=export_result.dicom_seg_path,
            dicom_sr_path=export_result.dicom_sr_path,
            seg_status=export_result.seg_status,
            sr_status=export_result.sr_status,
            referenced_study_uid=export_result.referenced_study_uid,
            referenced_series_uid=export_result.referenced_series_uid,
            segments_exported=export_result.segments_exported,
            stow_uploaded=False,
            stow_response={"status": "SKIPPED_NO_DCM_FILES"},
            schema_summary=export_result.schema_summary,
        )

    resp = pacs_client.store_instances(to_push)
    return DicomExportResult(
        dicom_seg_path=export_result.dicom_seg_path,
        dicom_sr_path=export_result.dicom_sr_path,
        seg_status=export_result.seg_status,
        sr_status=export_result.sr_status,
        referenced_study_uid=export_result.referenced_study_uid,
        referenced_series_uid=export_result.referenced_series_uid,
        segments_exported=export_result.segments_exported,
        stow_uploaded=True,
        stow_response=resp,
        schema_summary=export_result.schema_summary,
    )
