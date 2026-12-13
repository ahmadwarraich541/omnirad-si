export type VisualizerModalityId = "triphasic-ct" | "multi-mri" | "oncology-pet-ct";

export interface TelemetryMetric {
  label: string;
  value: string;
  unit?: string;
  accent?: "teal" | "cyan" | "slate";
}

export interface LesionAnchorCoords {
  cx: number;
  cy: number;
  rx: number;
  ry: number;
  elbowX: number;
  elbowY: number;
  badgeSide: "left" | "right";
}

export interface VisualizerModalitySpec {
  id: VisualizerModalityId;
  tabLabel: string;
  studyTitle: string;
  imageSrc: string;
  overlayTheme: "cyan" | "amber";
  protocolCode: string;
  sliceCoord: string;
  gantryAngle: string;
  calloutHeadline: string;
  calloutSubline: string;
  lesionCoords: LesionAnchorCoords;
  primaryCalloutTitle: string;
  primaryCalloutValue: string;
  secondaryCalloutTitle: string;
  secondaryCalloutValue: string;
  consensusStatus: string;
  verificationStatus: string;
  reviewerLabel: string;
  telemetryCards: TelemetryMetric[];
  sequenceBadges: string[];
}

export const VISUALIZER_MODALITIES: Record<VisualizerModalityId, VisualizerModalitySpec> = {
  "triphasic-ct": {
    id: "triphasic-ct",
    tabLabel: "Triphasic CT",
    studyTitle: "Triphasic Contrast-Enhanced Abdomen",
    imageSrc: "/scans/ct-abdomen-axial.png",
    overlayTheme: "cyan",
    protocolCode: "CT-HEP-3PH • 0.625 mm Isotropic",
    sliceCoord: "Z: -142.5 mm • W:350 L:50",
    gantryAngle: "GANTRY 0.0° • KVP 120",
    calloutHeadline: "LESION 50.0 mm",
    calloutSubline: "41.0 HU • Δ-46.5 HU",
    lesionCoords: {
      cx: 34.2,
      cy: 53.5,
      rx: 6.4,
      ry: 6.4,
      elbowX: 52,
      elbowY: 13.5,
      badgeSide: "right",
    },
    primaryCalloutTitle: "Liver Volume",
    primaryCalloutValue: "1477.7 cc",
    secondaryCalloutTitle: "Focal Lesion (Seg VI/VII)",
    secondaryCalloutValue: "50 mm / 41.0 HU",
    consensusStatus: "3/3 Volumetric Engines Concordant",
    verificationStatus: "Radiologist Verified",
    reviewerLabel: "Consultant Body Radiologist (PMDC)",
    telemetryCards: [
      { label: "Liver Volume", value: "1477.7", unit: "cc", accent: "teal" },
      { label: "Focal Lesion", value: "50 mm / 41.0", unit: "HU", accent: "cyan" },
      { label: "Lesion Delta", value: "Δ-46.5", unit: "HU", accent: "slate" },
    ],
    sequenceBadges: ["Non-Contrast", "Arterial", "Portal Venous"],
  },
  "multi-mri": {
    id: "multi-mri",
    tabLabel: "Multi-Sequence MRI",
    studyTitle: "3.0T Multi-Sequence Neuro Structural Study",
    imageSrc: "/scans/mri-brain-axial.png",
    overlayTheme: "cyan",
    protocolCode: "MR-NEURO-4SEQ • 3D MPRAGE",
    sliceCoord: "Z: +24.8 mm • TR/TE 2200/2.9",
    gantryAngle: "B0 3.0T • SAR 1.4 W/KG",
    calloutHeadline: "FOCUS 14.2 mm",
    calloutSubline: "DWI+ • ADC 0.68",
    lesionCoords: {
      cx: 60.8,
      cy: 45.8,
      rx: 4.8,
      ry: 5.4,
      elbowX: 47.5,
      elbowY: 13.5,
      badgeSide: "left",
    },
    primaryCalloutTitle: "Brain Parenchyma",
    primaryCalloutValue: "1384.2 cc",
    secondaryCalloutTitle: "Target Focus",
    secondaryCalloutValue: "14.2 mm / DWI Hyperintense",
    consensusStatus: "3/3 Volumetric Engines Concordant",
    verificationStatus: "Radiologist Verified",
    reviewerLabel: "Consultant Neuroradiologist (PMDC)",
    telemetryCards: [
      { label: "Brain Parenchyma", value: "1384.2", unit: "cc", accent: "teal" },
      { label: "Target Focus", value: "14.2 mm", unit: "DWI+", accent: "cyan" },
      { label: "ADC Mean", value: "0.68", unit: "×10⁻³ mm²/s", accent: "slate" },
    ],
    sequenceBadges: ["T1", "T2", "FLAIR", "DWI"],
  },
  "oncology-pet-ct": {
    id: "oncology-pet-ct",
    tabLabel: "Oncology PET/CT",
    studyTitle: "18F-FDG Whole-Body Metabolic Staging",
    imageSrc: "/scans/pet-ct-abdomen-axial.png",
    overlayTheme: "amber",
    protocolCode: "PET-CT-FDG • TOF-OSEM",
    sliceCoord: "Z: -86.0 mm • FUSED SUV",
    gantryAngle: "BED 4/7 • 60 MIN UPTAKE",
    calloutHeadline: "SUVmax 8.4",
    calloutSubline: "MTV 18.6 cc • TLG",
    lesionCoords: {
      cx: 34.5,
      cy: 47.0,
      rx: 6.8,
      ry: 6.5,
      elbowX: 52,
      elbowY: 13.5,
      badgeSide: "right",
    },
    primaryCalloutTitle: "Primary Metabolic",
    primaryCalloutValue: "SUVmax 8.4",
    secondaryCalloutTitle: "Metabolic Tumor Vol",
    secondaryCalloutValue: "18.6 cc • TLG 112.4 g",
    consensusStatus: "3/3 Volumetric Engines Concordant",
    verificationStatus: "Radiologist Verified",
    reviewerLabel: "Consultant Nuclear & Radiology (PMDC)",
    telemetryCards: [
      { label: "Metabolic", value: "SUVmax 8.4", unit: "FDG", accent: "teal" },
      { label: "MTV / TLG", value: "18.6 cc", unit: "112.4 g", accent: "cyan" },
      { label: "Hepatic Ref", value: "SUVmean 2.3", unit: "Deauville 5", accent: "slate" },
    ],
    sequenceBadges: ["CT Attenuation", "18F-FDG PET", "Fused Staging"],
  },
};

export interface ModalityCardData {
  id: "ct" | "mri" | "pet-ct";
  title: string;
  subtitle: string;
  protocolTag: string;
  turnaround: string;
  capabilities: string[];
  biomarkers: string[];
}

export const MODALITY_CARDS: ModalityCardData[] = [
  {
    id: "ct",
    title: "CT Scan Reading",
    subtitle: "Multi-Phase Volumetric & Hounsfield Biomarker Precision",
    protocolTag: "Non-Contrast • Arterial • Portal Venous",
    turnaround: "Priority Triage < 45 min",
    capabilities: [
      "Multi-phase (Non-Contrast, Arterial, Portal Venous) 3D organ volumetry",
      "Calibrated Hounsfield Unit (HU) tissue & attenuation biomarkers",
      "Focal hepatic, pancreatic, renal, and pulmonary lesion detection",
      "Automated urolithiasis and biliary calculus screening with size/HU",
    ],
    biomarkers: ["3D Volumetry (cc)", "HU Washout", "Sub-mm Calipers"],
  },
  {
    id: "mri",
    title: "MRI Reading",
    subtitle: "Multi-Sequence Tissue Characterization & Structural Mapping",
    protocolTag: "T1 • T2 • FLAIR • DWI • Contrast-Enhanced",
    turnaround: "Subspecialist Sign-Off < 4 hrs",
    capabilities: [
      "Cross-sequence registration across T1, T2, FLAIR, DWI, and post-contrast",
      "Automated 3D structural parcellation and volumetric asymmetry indexing",
      "Neurological, abdominal, pelvic, and musculoskeletal precision reporting",
      "Quantitative diffusion (ADC) and enhancement kinetics verification",
    ],
    biomarkers: ["ADC Mapping", "FLAIR Load", "3D Segmentation"],
  },
  {
    id: "pet-ct",
    title: "PET/CT Reading",
    subtitle: "Fused Anatomical-Metabolic Oncology Staging & Quantification",
    protocolTag: "18F-FDG • PSMA • Fused Volumetric CT",
    turnaround: "Oncology Board Ready < 6 hrs",
    capabilities: [
      "Fused anatomical-metabolic oncology evaluation across whole-body beds",
      "Automated SUVmax, SUVmean, MTV, and TLG quantitative profiling",
      "Multi-organ nodal and distant staging with longitudinal delta tracking",
      "Physiologic hepatic and mediastinal blood-pool reference normalization",
    ],
    biomarkers: ["SUVmax / SUVmean", "MTV (cc)", "TLG (g)"],
  },
];

export interface PatientStep {
  stepNumber: string;
  title: string;
  description: string;
  detail: string;
}

export const PATIENT_JOURNEY_STEPS: PatientStep[] = [
  {
    stepNumber: "01",
    title: "Upload DICOM / CD / Scan Link",
    description:
      "Securely submit your CT, MRI, or PET/CT files directly from hospital CDs, USB folders, or diagnostic portal links in seconds.",
    detail: "Encrypted TLS 1.3 upload • Zero software install",
  },
  {
    stepNumber: "02",
    title: "Superintelligence 3D Quantitative Analysis",
    description:
      "Our Multi-Modal Superintelligence Engine performs volumetric organ segmentation, sub-millimeter lesion sizing, and HU/SUV verification.",
    detail: "Deterministic numeric auditing • Multi-model consensus",
  },
  {
    stepNumber: "03",
    title: "Consultant Radiologist Review & Sign-Off",
    description:
      "A PMDC-licensed Consultant Radiologist audits every volumetric measurement, inspects orthogonal slices, and legally co-signs the final report.",
    detail: "Mandatory human-in-the-loop accountability",
  },
  {
    stepNumber: "04",
    title: "Download Structured Report & Plain-Language Summary",
    description:
      "Receive both a clinical RSNA-structured report for your physician and a clear, jargon-free plain-language summary for your family.",
    detail: "Key annotated slices • Second-opinion clarity",
  },
];

export interface EnterpriseCapability {
  title: string;
  description: string;
  specTag: string;
}

export const ENTERPRISE_CAPABILITIES: EnterpriseCapability[] = [
  {
    title: "PACS / DICOMweb / HL7 Integration",
    description:
      "Seamless bidirectional routing via DICOM C-STORE, DICOMweb (QIDO/WADO/STOW), and HL7 v2/FHIR worklist synchronization.",
    specTag: "Zero Workflow Disruption",
  },
  {
    title: "High-Volume Automated Triage",
    description:
      "Immediate prioritization of critical pulmonary, intracranial, and hepatobiliary findings across high-throughput imaging queues.",
    specTag: "< 90 sec Engine Triage",
  },
  {
    title: "Consistent RSNA-Structured Reporting",
    description:
      "Eliminates inter-observer formatting variance with standardized RSNA-aligned headings, organ tables, and reproducible 3D metrics.",
    specTag: "100% Schema Consistency",
  },
  {
    title: "Branded Hospital & Lab Templates",
    description:
      "Exports PDF, HL7 ORU, and DICOM Structured Reports carrying your hospital or diagnostic center letterhead and clinician credentials.",
    specTag: "White-Label Ready",
  },
  {
    title: "24/7 Consultant Radiologist Coverage",
    description:
      "Round-the-clock overflow and subspecialty second-read coverage backed by PMDC-registered Consultant Radiologists.",
    specTag: "24/7 Clinical Sign-Off",
  },
  {
    title: "On-Premise Workstation Compatibility",
    description:
      "Deploys cleanly inside hospital data centers or lab workstations running standard 24 GB clinical GPUs with zero external PHI egress.",
    specTag: "24 GB Clinical GPU",
  },
];

export interface ArchitectureLayer {
  layerNumber: string;
  title: string;
  subtitle: string;
  description: string;
  controls: string[];
  metricBadge: string;
}

export const ARCHITECTURE_LAYERS: ArchitectureLayer[] = [
  {
    layerNumber: "LAYER 01",
    title: "Multi-Model 3D Volumetric Consensus",
    subtitle: "Cross-Verified Neural Anatomy Engines",
    description:
      "Three independent 3D volumetric segmentation and lesion-localization architectures process isotropic CT, MRI, and PET/CT volumes simultaneously, requiring geometric concordance before any contour is surfaced.",
    controls: [
      "Cross-architecture Dice overlap verification",
      "Multi-phase & multi-sequence co-registration",
      "Sub-voxel boundary uncertainty scoring",
    ],
    metricBadge: "3/3 Consensus Gate",
  },
  {
    layerNumber: "LAYER 02",
    title: "Deterministic Quantitative Guardrails",
    subtitle: "Physics-Verified Numeric Auditing",
    description:
      "Every anatomical measurement passes through deterministic physics and geometry validators—enforcing calibrated Hounsfield Unit ranges, SUV normalization, 3D caliper bounds, and zero-hallucination numeric auditing.",
    controls: [
      "Exact 3D diameters & Simpson/voxel volumetry",
      "HU & SUV physics sanity bounds check",
      "Zero-hallucination structured field binding",
    ],
    metricBadge: "Deterministic Audit",
  },
  {
    layerNumber: "LAYER 03",
    title: "Mandatory Consultant Radiologist Sign-Off",
    subtitle: "PMDC-Licensed Clinical Governance",
    description:
      "No diagnostic report is ever released autonomously. A board-certified, PMDC-registered Consultant Radiologist reviews the volumetric overlays, edits clinical impression, and applies cryptographic co-signature.",
    controls: [
      "Side-by-side slice & quantitative verification",
      "PMDC license binding & timestamped audit log",
      "Dual clinical + plain-language sign-off",
    ],
    metricBadge: "100% Co-Signed",
  },
];

export interface OrganMetricRow {
  structure: string;
  volumeOrSize: string;
  attenuationOrSignal: string;
  referenceRange: string;
  auditStatus: "Normal" | "Attention";
}

export interface DifferentialItem {
  rank: string;
  diagnosis: string;
  concordance: string;
  imagingEvidence: string;
  clinicalAction: string;
}

export interface OrthogonalSliceInfo {
  plane: "Axial" | "Coronal" | "Sagittal";
  imageSrc: string;
  sliceNumber: string;
  coordinate: string;
  windowLevel: string;
  measurementNote: string;
  roiHu: string;
  orientationMarkers: {
    top: string;
    bottom: string;
    left: string;
    right: string;
  };
  lesionCoords: {
    cx: number;
    cy: number;
    rx: number;
    ry: number;
  };
}

export const SAMPLE_CLINICAL_REPORT = {
  studyId: "OMR-CT-2026-08419",
  patientAlias: "Anonymized Clinical Reference • Adult, 54Y",
  modality: "Triphasic Contrast-Enhanced CT Abdomen",
  acquisitionDate: "2026-12-10 • 0.625 mm Isotropic",
  turnaroundTime: "38 mins (Engine + Consultant Sign-Off)",
  rsnaFindings: [
    {
      section: "LIVER & BILIARY TREE",
      text: "Total liver volume measures 1477.7 cc with homogeneous background parenchymal attenuation (54.2 HU portal venous). Within hepatic segments VI/VII, there is a well-circumscribed focal lesion measuring 50.0 × 42.3 mm (volume 44.8 cc) demonstrating baseline attenuation of 41.0 HU, peripheral nodular arterial enhancement (+28.4 HU delta), and progressive centripetal fill-in without washout. Intrahepatic and common bile ducts are nondilated (CBD 4.8 mm).",
      highlights: ["1477.7 cc", "50.0 × 42.3 mm", "41.0 HU", "+28.4 HU"],
    },
    {
      section: "PANCREAS, SPLEEN & ADRENALS",
      text: "The pancreas measures 76.4 cc with preserved lobular contour, 44.1 HU parenchymal attenuation, and no focal ductal dilation. Spleen is normal in volume (194.6 cc; 48.5 HU). Bilateral adrenal glands are unremarkable.",
      highlights: ["76.4 cc", "194.6 cc"],
    },
    {
      section: "KIDNEYS & VASCULATURE",
      text: "Right kidney measures 162.8 cc (36.4 HU) and left kidney measures 168.1 cc (35.9 HU) with symmetric nephrograms and no hydronephrosis or radiopaque calculi. Portal vein and hepatic veins are patent.",
      highlights: ["162.8 cc", "168.1 cc"],
    },
    {
      section: "IMPRESSION",
      text: "1. Solitary 50.0 mm hepatic segment VI/VII lesion exhibiting classic peripheral discontinuous nodular arterial enhancement and centripetal fill-in — imaging features most consistent with a benign cavernous hepatic hemangioma. 2. Normal hepatic, splenic, pancreatic, and bilateral renal volumetric biomarkers. No biliary obstruction or radiopaque calculus.",
      highlights: ["50.0 mm", "cavernous hepatic hemangioma"],
    },
  ],
  plainLanguageSummary: {
    headline: "What Your Scan Shows — Plain-Language Summary",
    summary:
      "Your triphasic abdominal CT scan shows normal size and healthy tissue density across your liver (1477.7 cc), pancreas, spleen, and both kidneys. There is one 5.0 cm (50 mm) spot in the right side of the liver (segments VI/VII). Because of the specific way contrast dye enters this spot from its outer edge inward, it has the classic appearance of a benign (non-cancerous) blood-vessel cluster called a hepatic hemangioma.",
    nextSteps: [
      "Share this verified report with your referring physician or hepatologist for routine clinical correlation.",
      "No kidney stones, bile duct blockage, or abnormal lymph node enlargement was detected.",
      "If you have prior abdominal scans, comparing them can confirm long-term stability.",
    ],
  },
  organMetrics: [
    {
      structure: "Liver (Total Parenchyma)",
      volumeOrSize: "1477.7 cc",
      attenuationOrSignal: "54.2 HU (Portal)",
      referenceRange: "1200 – 1750 cc",
      auditStatus: "Normal",
    },
    {
      structure: "Focal Hepatic Lesion (Seg VI/VII)",
      volumeOrSize: "50.0 × 42.3 mm (44.8 cc)",
      attenuationOrSignal: "41.0 HU (Non-Con) / +28.4 HU Art",
      referenceRange: "Target ROI Evaluated",
      auditStatus: "Attention",
    },
    {
      structure: "Spleen",
      volumeOrSize: "194.6 cc",
      attenuationOrSignal: "48.5 HU",
      referenceRange: "110 – 310 cc",
      auditStatus: "Normal",
    },
    {
      structure: "Pancreas",
      volumeOrSize: "76.4 cc",
      attenuationOrSignal: "44.1 HU",
      referenceRange: "55 – 95 cc",
      auditStatus: "Normal",
    },
    {
      structure: "Right Kidney",
      volumeOrSize: "162.8 cc",
      attenuationOrSignal: "36.4 HU (Baseline)",
      referenceRange: "125 – 205 cc",
      auditStatus: "Normal",
    },
    {
      structure: "Left Kidney",
      volumeOrSize: "168.1 cc",
      attenuationOrSignal: "35.9 HU (Baseline)",
      referenceRange: "125 – 205 cc",
      auditStatus: "Normal",
    },
  ] satisfies OrganMetricRow[],
  orthogonalSlices: [
    {
      plane: "Axial",
      imageSrc: "/scans/mpr-axial.png",
      sliceNumber: "Slice 118 / 284",
      coordinate: "Z: -142.5 mm",
      windowLevel: "Soft Tissue (W:350 / L:50)",
      measurementNote: "Long Axis: 50.0 mm • Short Axis: 42.3 mm",
      roiHu: "ROI Mean: 41.0 HU (SD ± 4.2)",
      orientationMarkers: { top: "A", bottom: "P", left: "R", right: "L" },
      lesionCoords: { cx: 35.0, cy: 54.0, rx: 6.6, ry: 6.6 },
    },
    {
      plane: "Coronal",
      imageSrc: "/scans/mpr-coronal.png",
      sliceNumber: "Slice 164 / 512",
      coordinate: "Y: +31.2 mm",
      windowLevel: "Portal Venous (W:350 / L:50)",
      measurementNote: "Craniocaudal Span: 46.8 mm • Subcapsular Seg VI/VII",
      roiHu: "Arterial Rim Peak: 118.4 HU",
      orientationMarkers: { top: "S", bottom: "I", left: "R", right: "L" },
      lesionCoords: { cx: 31.8, cy: 44.8, rx: 5.5, ry: 5.5 },
    },
    {
      plane: "Sagittal",
      imageSrc: "/scans/mpr-sagittal.png",
      sliceNumber: "Slice 212 / 512",
      coordinate: "X: -84.6 mm",
      windowLevel: "Triphasic Overlay (W:350 / L:50)",
      measurementNote: "AP Diameter: 44.1 mm • Diaphragmatic Clearance: 14.2 mm",
      roiHu: "Delayed Retention: 79.6 HU",
      orientationMarkers: { top: "S", bottom: "I", left: "A", right: "P" },
      lesionCoords: { cx: 41.2, cy: 41.5, rx: 6.2, ry: 6.2 },
    },
  ] satisfies OrthogonalSliceInfo[],
  differentials: [
    {
      rank: "Primary Concordance",
      diagnosis: "Cavernous Hepatic Hemangioma (Benign)",
      concordance: "High Morphologic & Kinetic Match",
      imagingEvidence:
        "Peripheral discontinuous nodular arterial enhancement iso-attenuating to aorta, followed by progressive centripetal fill-in on portal venous phase without portal washout.",
      clinicalAction:
        "Routine clinical correlation; optional 6-month ultrasound stability check or hepatology review if symptomatic.",
    },
    {
      rank: "Secondary Consideration",
      diagnosis: "Focal Nodular Hyperplasia (FNH) — Atypical",
      concordance: "Low-Moderate Match",
      imagingEvidence:
        "Lacks homogeneous early arterial hyper-enhancement and central stellate scar; lesion size (50.0 mm) and peripheral puddling favor hemangioma.",
      clinicalAction:
        "Hepatobiliary contrast MRI only if clinical history suggests diagnostic ambiguity.",
    },
    {
      rank: "Excluded / Unlikely",
      diagnosis: "Hypervascular Hepatic Neoplasm / HCC",
      concordance: "Low Match",
      imagingEvidence:
        "No non-cirrhotic washout, no capsule pseudocapsule appearance, and background liver parenchyma demonstrates normal smooth volume (1477.7 cc).",
      clinicalAction:
        "Correlate with baseline serum AFP and liver function panel per standard physician discretion.",
    },
  ] satisfies DifferentialItem[],
  signOff: {
    radiologistName: "Dr. Aiw, MBBS, FCPS (Diagnostic Radiology)",
    subspecialty: "Consultant Body & Hepatobiliary Radiologist",
    pmdcLicense: "PMDC Reg: 48291-P",
    signedTimestamp: "2026-12-10 14:42:19 PKT",
    auditChecksum: "SHA256: 9f4c82d1...e31b704a",
  },
};
