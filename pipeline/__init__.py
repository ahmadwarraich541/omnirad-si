"""
Core Multi-Model 3D CT Clinical Co-Pilot (v3.1) pipeline package.

Commercial-Clean, CT-Only, Strictly English Radiologist-to-Radiologist Modules:
  - input_gate.py         : Mandatory pre-inference OOD gate (NCCT head & abdomen rules)
  - numeric_guard.py      : Isolated Python formula sandbox + draft-to-JSON numeric verifier
  - audit_logger.py       : QMS JSONL/SQLite audit trail & MONAI Label active-learning queue
  - dicom_ingest.py       : Lab-ready DICOM series sorting, HU conversion, and PHI anonymization
  - pacs_client.py        : Orthanc DICOMweb PACS client (QIDO-RS, WADO-RS, STOW-RS)
  - dicom_export.py       : Clinical DICOM-SEG & DICOM-SR exporter with STOW-RS upload
  - multi_series_engine.py: Multi-series study triage, phase classifier & SimpleITK co-registration
  - ingest_preprocess.py  : MONAI DICOM/NIfTI loading, raw HU preservation, windowing, and voxel spacing
  - stage1_anatomy.py     : Stage 1 — TotalSegmentator (Apache-2.0) / MONAI WholeBody anatomical atlas
  - stage2_detection.py   : Stage 2 — Deterministic HU/multi-phase + VLM abnormality proposals
  - stage3_segmentation.py: Stage 3 — Targeted 3D segmentation refinement & connected-component engine
  - stage4_classification.py: Stage 4 — Multi-phase HU + morphological lesion classification
  - vlm/                  : Commercial-clean 3D VLM suite (MedGemma 2 E4B, Merlin, Pillar0-HeadCT)
  - adapters/             : nnU-Net v2 task adapter, TotalSegmentator (`total`), VISTA-3D annotation backend
  - lesion_analysis.py    : 3D 26-connected-component lesion engine, host-organ containment & whole-organ FP gate
  - hu_biomarkers.py      : Auto contrast-phase estimation, calcification/cyst detectors & multi-organ HU panel
  - visualize.py          : Radiological R/L oriented planes, multi-window RGB & multi-phase comparisons
  - segment_measure.py    : Deterministic 3D mask metrics & region sweep catalog
  - nnunet_baseline.py    : nnU-Net v2 / MONAI 104-class wholeBody_ct_segmentation baseline
  - consensus_engine.py   : Multi-model reconciliation, pelvic-bladder ascites gate & tiering
  - report_drafter.py     : MedGemma two-pass English drafter, differential synthesis & Critic Verifier
  - report_exporter.py    : Printable HTML & ReportLab PDF draft report exporter
  - run_end_to_end.py     : Hardware-profiled orchestrator (`--module head_ich | abdomen`, `colab_t4` | `hospital_24gb`)
"""
