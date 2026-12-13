export interface NavLinkItem {
  label: string;
  href: string;
  audienceTarget?: "patients" | "hospitals";
}

export const BRAND = {
  brandName: "omniRAD SI",
  domain: "omnirad.si",
  tagline: "Multi-Modal Radiology Superintelligence — Verified by Consultant Radiologists",
  drapStatus: "DRAP Registered Medical Device Software",
  drapRegNumber: "DRAP-MDMC-XXXX",
  regulatoryNote:
    "All reports are generated via our Multi-Modal Superintelligence Engine and mandatorily reviewed & co-signed by PMDC-licensed Consultant Radiologists.",
  footerDisclaimer:
    "All diagnostic reports are finalized and signed by qualified Consultant Radiologists.",
  clinicalEmail: "clinical@omnirad.si",
  enterpriseEmail: "enterprise@omnirad.si",
  turnaroundSummary: "Sub-60 min Priority Triage • Same-Day Verified Reports",
  modalities: ["CT", "MRI", "PET/CT"] as const,
  navLinks: [
    { label: "Modalities", href: "#modalities" },
    { label: "For Patients", href: "#audiences", audienceTarget: "patients" },
    { label: "For Hospitals & Labs", href: "#audiences", audienceTarget: "hospitals" },
    { label: "Superintelligence", href: "#superintelligence" },
    { label: "Governance", href: "#governance" },
  ] satisfies NavLinkItem[],
} as const;
