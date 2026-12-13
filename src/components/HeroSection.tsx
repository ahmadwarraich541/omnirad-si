"use client";

import { ArrowRight, ShieldCheck, Stethoscope, ScanLine, Clock } from "lucide-react";
import { BRAND } from "@/config/brand";
import { RoboticVolumetricVisualizer } from "./RoboticVolumetricVisualizer";

interface HeroSectionProps {
  onPatientCta: () => void;
  onEnterpriseCta: () => void;
}

const TRUST_ITEMS = [
  {
    icon: ShieldCheck,
    label: "DRAP Registered",
    sub: BRAND.drapRegNumber,
  },
  {
    icon: Stethoscope,
    label: "Consultant Radiologist Signed",
    sub: "PMDC Verified",
  },
  {
    icon: ScanLine,
    label: "CT • MRI • PET/CT",
    sub: "Multi-Modal Engine",
  },
  {
    icon: Clock,
    label: "Rapid Turnaround",
    sub: "Sub-60m Triage",
  },
];

export function HeroSection({ onPatientCta, onEnterpriseCta }: HeroSectionProps) {
  return (
    <section
      id="top"
      className="clinical-grid-bg relative overflow-hidden border-b border-slate-200"
    >
      {/* Subtle white radial mask to keep typography high-contrast */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 bg-[radial-gradient(ellipse_at_top_left,rgba(255,255,255,0.96)_30%,rgba(255,255,255,0.65)_100%)]"
      />

      <div className="relative mx-auto max-w-7xl px-4 py-12 sm:px-6 sm:py-16 lg:px-8 lg:py-20">
        <div className="grid grid-cols-1 items-center gap-10 lg:grid-cols-12 lg:gap-12">
          {/* Left Column: Clinical Positioning & Dual CTAs */}
          <div className="lg:col-span-6">
            <div className="inline-flex flex-wrap items-center gap-2 rounded-full border border-teal-200 bg-teal-50/80 px-3.5 py-1.5 text-xs font-semibold text-teal-800">
              <span className="h-2 w-2 rounded-full bg-teal-600" />
              <span>Multi-Modal Radiology Superintelligence</span>
              <span className="text-teal-400">•</span>
              <span className="font-mono text-[11px]">{BRAND.drapRegNumber}</span>
            </div>

            <h1 className="mt-5 text-3xl font-extrabold tracking-tight text-slate-900 sm:text-5xl sm:leading-[1.1]">
              Superintelligence Radiology.{" "}
              <span className="text-teal-700">
                Verified by Consultant Radiologists.
              </span>
            </h1>

            <p className="mt-5 max-w-xl text-base leading-relaxed text-slate-600 sm:text-lg">
              Deterministic Quantitative Diagnostic Intelligence across{" "}
              <strong className="font-semibold text-slate-900">
                CT, MRI, and PET/CT
              </strong>{" "}
              studies. Deliver sub-millimeter 3D organ volumetry, calibrated HU and
              SUV biomarkers, and rapid turnaround—every report mandatorily audited
              and co-signed by PMDC-licensed Consultant Radiologists.
            </p>

            {/* Dual Action CTAs */}
            <div className="mt-8 flex flex-col gap-3 sm:flex-row sm:items-center">
              <button
                type="button"
                onClick={onPatientCta}
                className="inline-flex items-center justify-center gap-2 rounded-xl bg-teal-700 px-6 py-3.5 text-sm font-semibold text-white shadow-sm transition-all hover:bg-teal-800 focus:outline-none focus-visible:ring-2 focus-visible:ring-teal-700 focus-visible:ring-offset-2 sm:text-base"
              >
                <span>Get Your Scan Reviewed</span>
                <ArrowRight className="h-4 w-4" aria-hidden="true" />
              </button>
              <button
                type="button"
                onClick={onEnterpriseCta}
                className="inline-flex items-center justify-center gap-2 rounded-xl border border-slate-300 bg-white px-6 py-3.5 text-sm font-semibold text-slate-800 shadow-sm transition-all hover:border-sky-600 hover:text-sky-700 focus:outline-none focus-visible:ring-2 focus-visible:ring-sky-600 sm:text-base"
              >
                <span>Request Lab / Hospital Demo</span>
              </button>
            </div>

            {/* 4-Item Clinical Trust Bar */}
            <div className="mt-10 grid grid-cols-2 gap-3 border-t border-slate-200 pt-6 sm:grid-cols-4">
              {TRUST_ITEMS.map((item) => {
                const Icon = item.icon;
                return (
                  <div
                    key={item.label}
                    className="rounded-xl border border-slate-200/90 bg-white/95 p-3 shadow-sm"
                  >
                    <Icon className="h-4 w-4 text-teal-700" aria-hidden="true" />
                    <div className="mt-2 text-xs font-bold leading-snug text-slate-900">
                      {item.label}
                    </div>
                    <div className="mt-0.5 font-mono text-[10px] text-slate-500">
                      {item.sub}
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* Right Column: Interactive Robotic Multi-Modal Visualizer */}
          <div className="lg:col-span-6">
            <RoboticVolumetricVisualizer />
          </div>
        </div>
      </div>
    </section>
  );
}
