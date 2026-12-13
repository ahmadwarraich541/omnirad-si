import { ShieldCheck, Stethoscope, Lock, FileCheck2 } from "lucide-react";
import { BRAND } from "@/config/brand";

export function GovernanceSection() {
  return (
    <section
      id="governance"
      className="border-b border-slate-200 bg-white py-16 sm:py-20"
    >
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
        <div className="max-w-3xl">
          <div className="font-mono text-xs font-semibold uppercase tracking-widest text-teal-700">
            Clinical Governance &amp; Regulatory Assurance
          </div>
          <h2 className="mt-2.5 text-2xl font-bold tracking-tight text-slate-900 sm:text-4xl">
            DRAP Registered. Clinician Governed. End-to-End Encrypted.
          </h2>
          <p className="mt-3 text-base leading-relaxed text-slate-600">
            Built for clinical accountability from day one. Every volumetric
            biomarker and structured report operates under strict medical device
            governance and human Consultant Radiologist authority.
          </p>
        </div>

        <div className="mt-10 grid grid-cols-1 gap-6 lg:grid-cols-3">
          {/* Card 1: DRAP Registration */}
          <div className="flex flex-col justify-between rounded-2xl border border-teal-200 bg-teal-50/40 p-6 shadow-sm">
            <div>
              <div className="flex items-center justify-between">
                <div className="flex h-10 w-10 items-center justify-center rounded-xl bg-teal-700 text-white">
                  <ShieldCheck className="h-5 w-5" aria-hidden="true" />
                </div>
                <span className="rounded-md bg-white px-2.5 py-1 font-mono text-xs font-bold text-teal-800 ring-1 ring-teal-200">
                  {BRAND.drapRegNumber}
                </span>
              </div>
              <h3 className="mt-5 text-lg font-bold text-slate-900">
                DRAP Registration &amp; Compliance
              </h3>
              <p className="mt-2 text-sm leading-relaxed text-slate-700">
                {BRAND.drapStatus}. Engineered with traceable versioning,
                deterministic numeric boundaries, and full regulatory audit
                documentation for hospital procurement and clinical QA boards.
              </p>
            </div>
            <div className="mt-5 border-t border-teal-200/80 pt-3 font-mono text-xs font-semibold text-teal-800">
              Verified Medical Device Software Status
            </div>
          </div>

          {/* Card 2: Consultant Radiologist Board */}
          <div className="flex flex-col justify-between rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
            <div>
              <div className="flex items-center justify-between">
                <div className="flex h-10 w-10 items-center justify-center rounded-xl border border-slate-200 bg-slate-50 text-teal-700">
                  <Stethoscope className="h-5 w-5" aria-hidden="true" />
                </div>
                <span className="rounded-md bg-sky-50 px-2.5 py-1 font-mono text-xs font-semibold text-sky-800 ring-1 ring-sky-200">
                  PMDC Board
                </span>
              </div>
              <h3 className="mt-5 text-lg font-bold text-slate-900">
                Consultant Radiologist Board
              </h3>
              <p className="mt-2 text-sm leading-relaxed text-slate-600">
                Strict human-in-the-loop clinical accountability—never autonomous
                unverified output. Subspecialty body, neuro, MSK, and nuclear
                Consultant Radiologists inspect every study before release.
              </p>
            </div>
            <div className="mt-5 border-t border-slate-200 pt-3 font-mono text-xs font-semibold text-slate-700">
              100% Mandatory PMDC Co-Signature
            </div>
          </div>

          {/* Card 3: Data Privacy & Encryption */}
          <div className="flex flex-col justify-between rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
            <div>
              <div className="flex items-center justify-between">
                <div className="flex h-10 w-10 items-center justify-center rounded-xl border border-slate-200 bg-slate-50 text-sky-700">
                  <Lock className="h-5 w-5" aria-hidden="true" />
                </div>
                <span className="rounded-md bg-slate-100 px-2.5 py-1 font-mono text-xs font-semibold text-slate-700">
                  TLS 1.3 + AES-256
                </span>
              </div>
              <h3 className="mt-5 text-lg font-bold text-slate-900">
                Data Privacy &amp; Encryption
              </h3>
              <p className="mt-2 text-sm leading-relaxed text-slate-600">
                End-to-end encrypted DICOM transit and storage, automated DICOM
                tag PHI anonymization options, role-based access control, and
                immutable cryptographic audit trails for every study.
              </p>
            </div>
            <div className="mt-5 border-t border-slate-200 pt-3 font-mono text-xs font-semibold text-slate-700">
              Zero-Egress On-Premise Option
            </div>
          </div>
        </div>

        {/* Regulatory Callout Banner */}
        <div className="mt-8 flex flex-col items-start justify-between gap-4 rounded-2xl border border-slate-200 bg-slate-50 p-5 sm:flex-row sm:items-center">
          <div className="flex items-start gap-3">
            <FileCheck2
              className="mt-0.5 h-5 w-5 shrink-0 text-teal-700"
              aria-hidden="true"
            />
            <p className="text-sm font-medium leading-relaxed text-slate-800">
              {BRAND.regulatoryNote}
            </p>
          </div>
          <span className="shrink-0 rounded-lg border border-teal-200 bg-white px-3 py-1.5 font-mono text-xs font-semibold text-teal-800">
            {BRAND.brandName} Governance Protocol
          </span>
        </div>
      </div>
    </section>
  );
}
