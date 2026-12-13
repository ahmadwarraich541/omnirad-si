"use client";

import { motion, AnimatePresence } from "framer-motion";
import {
  UserRound,
  Building2,
  ArrowRight,
  Clock,
  FileText,
  Lock,
  Network,
  Zap,
  FileSpreadsheet,
  Award,
  Clock3,
  Cpu,
} from "lucide-react";
import {
  PATIENT_JOURNEY_STEPS,
  ENTERPRISE_CAPABILITIES,
} from "@/data/clinicalData";

interface AudienceSwitcherSectionProps {
  activeAudience: "patients" | "hospitals";
  onChangeAudience: (audience: "patients" | "hospitals") => void;
  onStartPatientInquiry: () => void;
  onStartEnterpriseInquiry: () => void;
}

const ENTERPRISE_ICONS = [
  Network,
  Zap,
  FileSpreadsheet,
  Award,
  Clock3,
  Cpu,
];

export function AudienceSwitcherSection({
  activeAudience,
  onChangeAudience,
  onStartPatientInquiry,
  onStartEnterpriseInquiry,
}: AudienceSwitcherSectionProps) {
  return (
    <section
      id="audiences"
      className="border-b border-slate-200 bg-slate-50/70 py-16 sm:py-20"
    >
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
        {/* Header + Segmented Audience Switcher */}
        <div className="flex flex-col justify-between gap-6 lg:flex-row lg:items-end">
          <div className="max-w-2xl">
            <div className="font-mono text-xs font-semibold uppercase tracking-widest text-teal-700">
              Clinical Workflows
            </div>
            <h2 className="mt-2.5 text-2xl font-bold tracking-tight text-slate-900 sm:text-4xl">
              Built for Individual Patients &amp; Enterprise Imaging Centers
            </h2>
            <p className="mt-3 text-base text-slate-600">
              Switch views to explore how {`omniRAD SI`} delivers second-opinion
              clarity for patients and seamless PACS-scale throughput for
              hospitals and diagnostic laboratories.
            </p>
          </div>

          <div
            role="tablist"
            aria-label="Audience workflow selector"
            className="inline-grid grid-cols-2 rounded-xl border border-slate-200 bg-white p-1.5 shadow-sm"
          >
            <button
              role="tab"
              type="button"
              aria-selected={activeAudience === "patients"}
              onClick={() => onChangeAudience("patients")}
              className={`relative inline-flex items-center justify-center gap-2 rounded-lg px-4 py-2.5 text-xs font-semibold transition-colors sm:px-5 sm:text-sm ${
                activeAudience === "patients"
                  ? "text-white"
                  : "text-slate-700 hover:text-slate-900"
              }`}
            >
              {activeAudience === "patients" && (
                <motion.span
                  layoutId="audience-pill"
                  transition={{ type: "spring", stiffness: 360, damping: 30 }}
                  className="absolute inset-0 rounded-lg bg-teal-700 shadow-sm"
                />
              )}
              <UserRound className="relative z-10 h-4 w-4" aria-hidden="true" />
              <span className="relative z-10">For Individual Patients</span>
            </button>

            <button
              role="tab"
              type="button"
              aria-selected={activeAudience === "hospitals"}
              onClick={() => onChangeAudience("hospitals")}
              className={`relative inline-flex items-center justify-center gap-2 rounded-lg px-4 py-2.5 text-xs font-semibold transition-colors sm:px-5 sm:text-sm ${
                activeAudience === "hospitals"
                  ? "text-white"
                  : "text-slate-700 hover:text-slate-900"
              }`}
            >
              {activeAudience === "hospitals" && (
                <motion.span
                  layoutId="audience-pill"
                  transition={{ type: "spring", stiffness: 360, damping: 30 }}
                  className="absolute inset-0 rounded-lg bg-teal-700 shadow-sm"
                />
              )}
              <Building2 className="relative z-10 h-4 w-4" aria-hidden="true" />
              <span className="relative z-10">For Hospitals &amp; Diagnostic Labs</span>
            </button>
          </div>
        </div>

        {/* Tab Content Panels */}
        <AnimatePresence mode="wait">
          {activeAudience === "patients" ? (
            <motion.div
              key="patients"
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -10 }}
              transition={{ duration: 0.22 }}
              className="mt-10"
            >
              {/* 4-Step Patient Journey */}
              <div className="grid grid-cols-1 gap-5 md:grid-cols-2 lg:grid-cols-4">
                {PATIENT_JOURNEY_STEPS.map((step) => (
                  <div
                    key={step.stepNumber}
                    className="relative flex flex-col justify-between rounded-2xl border border-slate-200 bg-white p-6 shadow-sm"
                  >
                    <div>
                      <div className="flex items-center justify-between">
                        <span className="inline-flex h-8 w-8 items-center justify-center rounded-lg bg-teal-50 font-mono text-xs font-bold text-teal-800 ring-1 ring-teal-200">
                          {step.stepNumber}
                        </span>
                        <span className="font-mono text-[10px] uppercase tracking-wider text-slate-400">
                          Patient Step
                        </span>
                      </div>
                      <h3 className="mt-4 text-base font-bold text-slate-900">
                        {step.title}
                      </h3>
                      <p className="mt-2 text-sm leading-relaxed text-slate-600">
                        {step.description}
                      </p>
                    </div>
                    <div className="mt-5 border-t border-slate-100 pt-3 font-mono text-[11px] font-medium text-teal-800">
                      {step.detail}
                    </div>
                  </div>
                ))}
              </div>

              {/* Patient Assurances + CTA */}
              <div className="mt-6 grid grid-cols-1 gap-4 rounded-2xl border border-slate-200 bg-white p-6 lg:grid-cols-12 lg:items-center">
                <div className="grid grid-cols-1 gap-4 sm:grid-cols-3 lg:col-span-8">
                  <div className="flex items-start gap-3">
                    <Clock className="mt-0.5 h-5 w-5 shrink-0 text-teal-700" aria-hidden="true" />
                    <div>
                      <div className="text-sm font-bold text-slate-900">
                        Rapid Turnaround
                      </div>
                      <p className="mt-0.5 text-xs text-slate-600">
                        Same-day Consultant-signed diagnostic clarity without waiting days.
                      </p>
                    </div>
                  </div>
                  <div className="flex items-start gap-3">
                    <FileText className="mt-0.5 h-5 w-5 shrink-0 text-sky-600" aria-hidden="true" />
                    <div>
                      <div className="text-sm font-bold text-slate-900">
                        Second-Opinion Clarity
                      </div>
                      <p className="mt-0.5 text-xs text-slate-600">
                        Clinical RSNA report plus a plain-language explanation for your family.
                      </p>
                    </div>
                  </div>
                  <div className="flex items-start gap-3">
                    <Lock className="mt-0.5 h-5 w-5 shrink-0 text-teal-700" aria-hidden="true" />
                    <div>
                      <div className="text-sm font-bold text-slate-900">
                        Strict Clinical Privacy
                      </div>
                      <p className="mt-0.5 text-xs text-slate-600">
                        Encrypted DICOM upload with optional automated identity masking.
                      </p>
                    </div>
                  </div>
                </div>
                <div className="flex justify-start lg:col-span-4 lg:justify-end">
                  <button
                    type="button"
                    onClick={onStartPatientInquiry}
                    className="inline-flex items-center gap-2 rounded-xl bg-teal-700 px-5 py-3 text-sm font-semibold text-white shadow-sm transition-colors hover:bg-teal-800"
                  >
                    <span>Submit Your Scan for Review</span>
                    <ArrowRight className="h-4 w-4" aria-hidden="true" />
                  </button>
                </div>
              </div>
            </motion.div>
          ) : (
            <motion.div
              key="hospitals"
              initial={{ opacity: 0, y: 10 }}
              animate={{ opacity: 1, y: 0 }}
              exit={{ opacity: 0, y: -10 }}
              transition={{ duration: 0.22 }}
              className="mt-10"
            >
              {/* 6 Enterprise B2B Cards */}
              <div className="grid grid-cols-1 gap-5 md:grid-cols-2 lg:grid-cols-3">
                {ENTERPRISE_CAPABILITIES.map((cap, index) => {
                  const Icon = ENTERPRISE_ICONS[index] ?? Cpu;
                  return (
                    <div
                      key={cap.title}
                      className="flex flex-col justify-between rounded-2xl border border-slate-200 bg-white p-6 shadow-sm"
                    >
                      <div>
                        <div className="flex items-center justify-between gap-2">
                          <div className="flex h-9 w-9 items-center justify-center rounded-lg border border-slate-200 bg-slate-50 text-teal-700">
                            <Icon className="h-5 w-5" aria-hidden="true" />
                          </div>
                          <span className="rounded-md bg-sky-50 px-2.5 py-1 font-mono text-[11px] font-semibold text-sky-800 ring-1 ring-sky-200">
                            {cap.specTag}
                          </span>
                        </div>
                        <h3 className="mt-4 text-base font-bold text-slate-900">
                          {cap.title}
                        </h3>
                        <p className="mt-2 text-sm leading-relaxed text-slate-600">
                          {cap.description}
                        </p>
                      </div>
                    </div>
                  );
                })}
              </div>

              {/* Enterprise Deployment Spec Strip + CTA */}
              <div className="mt-6 flex flex-col justify-between gap-4 rounded-2xl border border-slate-200 bg-white p-6 lg:flex-row lg:items-center">
                <div>
                  <div className="font-mono text-xs font-semibold uppercase tracking-wider text-teal-700">
                    On-Premise &amp; Hybrid PACS Deployment
                  </div>
                  <p className="mt-1 text-sm text-slate-700">
                    Deploy inside your hospital network on standard{" "}
                    <strong className="font-semibold text-slate-900">
                      24 GB clinical GPUs
                    </strong>{" "}
                    with DICOM C-STORE, DICOMweb, HL7 v2, and 24/7 Consultant
                    Radiologist sign-off routing.
                  </p>
                </div>
                <button
                  type="button"
                  onClick={onStartEnterpriseInquiry}
                  className="inline-flex shrink-0 items-center gap-2 rounded-xl bg-teal-700 px-5 py-3 text-sm font-semibold text-white shadow-sm transition-colors hover:bg-teal-800"
                >
                  <span>Schedule PACS Pilot Demo</span>
                  <ArrowRight className="h-4 w-4" aria-hidden="true" />
                </button>
              </div>
            </motion.div>
          )}
        </AnimatePresence>
      </div>
    </section>
  );
}
