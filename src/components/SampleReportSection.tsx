"use client";

import { useState } from "react";
import Image from "next/image";
import { motion, AnimatePresence } from "framer-motion";
import {
  FileText,
  Table2,
  Scan,
  ListOrdered,
  ShieldCheck,
  CheckCircle2,
  UserCheck,
  Eye,
  EyeOff,
} from "lucide-react";
import { BRAND } from "@/config/brand";
import {
  SAMPLE_CLINICAL_REPORT,
  type OrthogonalSliceInfo,
} from "@/data/clinicalData";

type ReportTab = "findings" | "metrics" | "slices" | "differentials";

const REPORT_TABS: { id: ReportTab; label: string; icon: typeof FileText }[] = [
  { id: "findings", label: "RSNA Findings", icon: FileText },
  { id: "metrics", label: "Quantitative Organ Metrics", icon: Table2 },
  { id: "slices", label: "Annotated Orthogonal Slices", icon: Scan },
  { id: "differentials", label: "Ranked Differentials", icon: ListOrdered },
];

function OrthogonalPacsViewport({
  slice,
  showSiOverlay,
}: {
  slice: OrthogonalSliceInfo;
  showSiOverlay: boolean;
}) {
  const { cx, cy, rx, ry } = slice.lesionCoords;

  return (
    <div className="relative aspect-square w-full overflow-hidden rounded-lg border border-slate-800 bg-[#05080D]">
      <Image
        src={slice.imageSrc}
        alt={`${slice.plane} CT multi-planar reconstruction`}
        fill
        sizes="(max-width: 768px) 90vw, 340px"
        className="object-cover"
      />

      {/* Subtle PACS Edge Vignette */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 shadow-[inset_0_0_20px_8px_#05080D]"
      />

      {/* Subtle 1px Laser Sweep Line */}
      {showSiOverlay && (
        <motion.div
          aria-hidden="true"
          initial={{ top: "5%", opacity: 0 }}
          animate={{
            top: ["5%", "95%", "5%"],
            opacity: [0, 0.7, 0.7, 0],
          }}
          transition={{
            duration: 4.8,
            repeat: Infinity,
            ease: "easeInOut",
          }}
          className="pointer-events-none absolute inset-x-0 z-10 h-px"
          style={{
            background:
              "linear-gradient(90deg, transparent 5%, rgba(6,182,212,0.85) 50%, transparent 95%)",
            boxShadow: "0 0 8px rgba(6,182,212,0.6)",
          }}
        />
      )}

      {/* Synchronized Pulsing Cyan Lesion Contour + Crosshairs + Orientation Markers */}
      <svg
        viewBox="0 0 100 100"
        className="pointer-events-none absolute inset-0 z-20 h-full w-full"
        aria-hidden="true"
      >
        {/* Subtle Reference Grid */}
        <line
          x1="50"
          y1="6"
          x2="50"
          y2="94"
          stroke="rgba(148,163,184,0.16)"
          strokeWidth="0.3"
          strokeDasharray="1.5 1.5"
        />
        <line
          x1="6"
          y1="50"
          x2="94"
          y2="50"
          stroke="rgba(148,163,184,0.16)"
          strokeWidth="0.3"
          strokeDasharray="1.5 1.5"
        />

        {/* R / L / A / P / S / I Orientation Markers */}
        <text
          x="50"
          y="4.5"
          textAnchor="middle"
          fontSize="3.4"
          fontWeight="700"
          fontFamily="monospace"
          fill="#CBD5E1"
        >
          {slice.orientationMarkers.top}
        </text>
        <text
          x="50"
          y="97.8"
          textAnchor="middle"
          fontSize="3.4"
          fontWeight="700"
          fontFamily="monospace"
          fill="#CBD5E1"
        >
          {slice.orientationMarkers.bottom}
        </text>
        <text
          x="3.2"
          y="51.2"
          textAnchor="middle"
          fontSize="3.4"
          fontWeight="700"
          fontFamily="monospace"
          fill="#CBD5E1"
        >
          {slice.orientationMarkers.left}
        </text>
        <text
          x="96.8"
          y="51.2"
          textAnchor="middle"
          fontSize="3.4"
          fontWeight="700"
          fontFamily="monospace"
          fill="#CBD5E1"
        >
          {slice.orientationMarkers.right}
        </text>

        {showSiOverlay && (
          <g>
            {/* Expanding Radar Ripple Ring */}
            <motion.ellipse
              cx={cx}
              cy={cy}
              rx={rx}
              ry={ry}
              fill="none"
              stroke="#06B6D4"
              strokeWidth="0.55"
              initial={{ scale: 0.95, opacity: 0.8 }}
              animate={{ scale: [0.95, 1.9], opacity: [0.8, 0] }}
              transition={{
                duration: 2.4,
                repeat: Infinity,
                ease: "easeOut",
              }}
              style={{ transformOrigin: `${cx}px ${cy}px` }}
            />

            {/* Pulsing Cyan/Teal Lesion Segmentation Contour */}
            <motion.ellipse
              cx={cx}
              cy={cy}
              rx={rx}
              ry={ry}
              fill="rgba(6, 182, 212, 0.18)"
              stroke="#06B6D4"
              strokeWidth="0.75"
              animate={{ opacity: [0.35, 0.85, 0.35] }}
              transition={{
                duration: 2.4,
                repeat: Infinity,
                ease: "easeInOut",
              }}
            />

            {/* Precision Orthogonal Caliper Crosshairs */}
            <g stroke="#22D3EE" strokeWidth="0.48" strokeOpacity="0.95">
              <line x1={cx - rx - 3} y1={cy} x2={cx + rx + 3} y2={cy} />
              <line x1={cx} y1={cy - ry - 3} x2={cx} y2={cy + ry + 3} />
              <line x1={cx - rx} y1={cy - 1.2} x2={cx - rx} y2={cy + 1.2} />
              <line x1={cx + rx} y1={cy - 1.2} x2={cx + rx} y2={cy + 1.2} />
              <line x1={cx - 1.2} y1={cy - ry} x2={cx + 1.2} y2={cy - ry} />
              <line x1={cx - 1.2} y1={cy + ry} x2={cx + 1.2} y2={cy + ry} />
            </g>
            <circle cx={cx} cy={cy} r="0.8" fill="#FFFFFF" />
          </g>
        )}
      </svg>

      {/* Frosted Dark-Glass Pill Badge (50.0 mm / 41.0 HU) */}
      {showSiOverlay && (
        <div className="pointer-events-none absolute right-2.5 top-2.5 z-30 rounded-md border border-cyan-400/50 bg-slate-950/80 px-2 py-1 font-mono text-[10px] font-semibold text-cyan-200 backdrop-blur-md shadow-md">
          50.0 mm / 41.0 HU
        </div>
      )}
    </div>
  );
}

export function SampleReportSection() {
  const [activeTab, setActiveTab] = useState<ReportTab>("findings");
  const [plainLanguageMode, setPlainLanguageMode] = useState(false);
  const [selectedPlane, setSelectedPlane] =
    useState<OrthogonalSliceInfo["plane"]>("Axial");
  const [showSiOverlay, setShowSiOverlay] = useState(true);

  const activeSlice =
    SAMPLE_CLINICAL_REPORT.orthogonalSlices.find(
      (s) => s.plane === selectedPlane
    ) ?? SAMPLE_CLINICAL_REPORT.orthogonalSlices[0];

  return (
    <section
      id="sample-report"
      className="border-b border-slate-200 bg-slate-50/70 py-16 sm:py-20"
    >
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
        <div className="flex flex-col justify-between gap-4 lg:flex-row lg:items-end">
          <div className="max-w-3xl">
            <div className="font-mono text-xs font-semibold uppercase tracking-widest text-teal-700">
              Interactive Clinical Report Showcase
            </div>
            <h2 className="mt-2.5 text-2xl font-bold tracking-tight text-slate-900 sm:text-4xl">
              What Patients, Physicians &amp; Labs Actually Receive
            </h2>
            <p className="mt-3 text-base text-slate-600">
              Explore a verified sample {`omniRAD SI`} structured report featuring
              RSNA headings, deterministic organ volumetry, annotated 3-plane
              orthogonal slices, ranked differentials, and PMDC Consultant
              Radiologist co-signature.
            </p>
          </div>

          <div className="inline-flex items-center gap-2 self-start rounded-xl border border-slate-200 bg-white p-1 shadow-sm lg:self-auto">
            <button
              type="button"
              onClick={() => setPlainLanguageMode(false)}
              className={`rounded-lg px-3.5 py-2 text-xs font-semibold transition-colors ${
                !plainLanguageMode
                  ? "bg-teal-700 text-white"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              Clinical RSNA View
            </button>
            <button
              type="button"
              onClick={() => {
                setPlainLanguageMode(true);
                setActiveTab("findings");
              }}
              className={`rounded-lg px-3.5 py-2 text-xs font-semibold transition-colors ${
                plainLanguageMode
                  ? "bg-teal-700 text-white"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              Patient Plain-Language
            </button>
          </div>
        </div>

        {/* Clinical Report Document Shell */}
        <div className="mt-8 overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm">
          {/* Study Metadata Banner */}
          <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-200 bg-slate-50 px-5 py-4 sm:px-6">
            <div>
              <div className="flex flex-wrap items-center gap-2">
                <span className="font-mono text-xs font-bold text-teal-800">
                  {SAMPLE_CLINICAL_REPORT.studyId}
                </span>
                <span className="rounded bg-white px-2 py-0.5 font-mono text-[11px] font-medium text-slate-600 ring-1 ring-slate-200">
                  {SAMPLE_CLINICAL_REPORT.acquisitionDate}
                </span>
              </div>
              <div className="mt-1 text-base font-bold text-slate-900">
                {SAMPLE_CLINICAL_REPORT.modality}
              </div>
              <div className="text-xs text-slate-600">
                {SAMPLE_CLINICAL_REPORT.patientAlias}
              </div>
            </div>
            <div className="flex flex-col items-start gap-1 sm:items-end">
              <span className="inline-flex items-center gap-1.5 rounded-full bg-teal-50 px-3 py-1 font-mono text-[11px] font-semibold text-teal-800 ring-1 ring-teal-200">
                <CheckCircle2
                  className="h-3.5 w-3.5 text-teal-700"
                  aria-hidden="true"
                />
                {SAMPLE_CLINICAL_REPORT.turnaroundTime}
              </span>
              <span className="font-mono text-[11px] text-slate-500">
                {BRAND.drapRegNumber} • Verified Output
              </span>
            </div>
          </div>

          {/* Interactive Report Tabs */}
          <div
            role="tablist"
            aria-label="Sample clinical report sections"
            className="flex flex-wrap gap-1 border-b border-slate-200 bg-white px-4 pt-3 sm:px-6"
          >
            {REPORT_TABS.map((tab) => {
              const Icon = tab.icon;
              const isActive = activeTab === tab.id;
              return (
                <button
                  key={tab.id}
                  role="tab"
                  type="button"
                  aria-selected={isActive}
                  onClick={() => setActiveTab(tab.id)}
                  className={`inline-flex items-center gap-2 border-b-2 px-3.5 py-2.5 text-xs font-semibold transition-colors sm:text-sm ${
                    isActive
                      ? "border-teal-700 text-teal-800"
                      : "border-transparent text-slate-600 hover:text-slate-900"
                  }`}
                >
                  <Icon className="h-4 w-4" aria-hidden="true" />
                  <span>{tab.label}</span>
                </button>
              );
            })}
          </div>

          {/* Report Content Viewport */}
          <div className="p-5 sm:p-6">
            <AnimatePresence mode="wait">
              {activeTab === "findings" && (
                <motion.div
                  key={plainLanguageMode ? "plain" : "rsna"}
                  initial={{ opacity: 0, y: 6 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -6 }}
                  transition={{ duration: 0.2 }}
                >
                  {plainLanguageMode ? (
                    <div className="rounded-xl border border-teal-200 bg-teal-50/40 p-5 sm:p-6">
                      <div className="font-mono text-xs font-semibold uppercase tracking-wider text-teal-800">
                        Patient-Friendly Explanation
                      </div>
                      <h3 className="mt-1.5 text-lg font-bold text-slate-900">
                        {SAMPLE_CLINICAL_REPORT.plainLanguageSummary.headline}
                      </h3>
                      <p className="mt-3 text-sm leading-relaxed text-slate-700 sm:text-base">
                        {SAMPLE_CLINICAL_REPORT.plainLanguageSummary.summary}
                      </p>
                      <div className="mt-5 border-t border-teal-200/70 pt-4">
                        <div className="text-xs font-bold uppercase tracking-wider text-slate-800">
                          Recommended Next Steps
                        </div>
                        <ul className="mt-2.5 space-y-2">
                          {SAMPLE_CLINICAL_REPORT.plainLanguageSummary.nextSteps.map(
                            (step) => (
                              <li
                                key={step}
                                className="flex items-start gap-2 text-sm text-slate-700"
                              >
                                <CheckCircle2
                                  className="mt-0.5 h-4 w-4 shrink-0 text-teal-700"
                                  aria-hidden="true"
                                />
                                <span>{step}</span>
                              </li>
                            )
                          )}
                        </ul>
                      </div>
                    </div>
                  ) : (
                    <div className="space-y-4">
                      {SAMPLE_CLINICAL_REPORT.rsnaFindings.map((block) => (
                        <div
                          key={block.section}
                          className="rounded-xl border border-slate-200 bg-slate-50/50 p-4"
                        >
                          <div className="flex flex-wrap items-center justify-between gap-2">
                            <h3 className="font-mono text-xs font-bold tracking-wider text-teal-800">
                              {block.section}
                            </h3>
                            <div className="flex flex-wrap gap-1.5">
                              {block.highlights.map((tag) => (
                                <span
                                  key={tag}
                                  className="rounded bg-white px-2 py-0.5 font-mono text-[11px] font-semibold text-sky-700 ring-1 ring-sky-200"
                                >
                                  {tag}
                                </span>
                              ))}
                            </div>
                          </div>
                          <p className="mt-2 text-sm leading-relaxed text-slate-700">
                            {block.text}
                          </p>
                        </div>
                      ))}
                    </div>
                  )}
                </motion.div>
              )}

              {activeTab === "metrics" && (
                <motion.div
                  key="metrics"
                  initial={{ opacity: 0, y: 6 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -6 }}
                  transition={{ duration: 0.2 }}
                  className="overflow-x-auto"
                >
                  <table className="w-full min-w-[640px] border-collapse text-left text-sm">
                    <thead>
                      <tr className="border-b border-slate-200 bg-slate-50 font-mono text-[11px] uppercase tracking-wider text-slate-600">
                        <th className="px-4 py-3 font-semibold">
                          Anatomical Structure
                        </th>
                        <th className="px-4 py-3 font-semibold">
                          3D Volume / Dimensions
                        </th>
                        <th className="px-4 py-3 font-semibold">
                          Attenuation / Kinetics
                        </th>
                        <th className="px-4 py-3 font-semibold">
                          Reference Range
                        </th>
                        <th className="px-4 py-3 font-semibold">Audit Status</th>
                      </tr>
                    </thead>
                    <tbody className="divide-y divide-slate-200">
                      {SAMPLE_CLINICAL_REPORT.organMetrics.map((row) => (
                        <tr key={row.structure} className="hover:bg-slate-50/60">
                          <td className="px-4 py-3 font-semibold text-slate-900">
                            {row.structure}
                          </td>
                          <td className="px-4 py-3 font-mono text-xs font-semibold text-teal-800">
                            {row.volumeOrSize}
                          </td>
                          <td className="px-4 py-3 font-mono text-xs text-slate-700">
                            {row.attenuationOrSignal}
                          </td>
                          <td className="px-4 py-3 font-mono text-xs text-slate-500">
                            {row.referenceRange}
                          </td>
                          <td className="px-4 py-3">
                            <span
                              className={`inline-flex rounded-full px-2.5 py-0.5 font-mono text-[11px] font-semibold ${
                                row.auditStatus === "Attention"
                                  ? "bg-sky-50 text-sky-800 ring-1 ring-sky-200"
                                  : "bg-teal-50 text-teal-800 ring-1 ring-teal-200"
                              }`}
                            >
                              {row.auditStatus}
                            </span>
                          </td>
                        </tr>
                      ))}
                    </tbody>
                  </table>
                </motion.div>
              )}

              {activeTab === "slices" && (
                <motion.div
                  key="slices"
                  initial={{ opacity: 0, y: 6 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -6 }}
                  transition={{ duration: 0.2 }}
                >
                  {/* 3-Plane MPR Toolbar with Raw vs. Superintelligence Overlay Toggle */}
                  <div className="mb-4 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-slate-50 px-4 py-2.5">
                    <div className="font-mono text-xs text-slate-700">
                      <span className="font-bold text-slate-900">
                        3-Plane Multi-Planar Reconstruction (MPR)
                      </span>{" "}
                      <span className="hidden text-slate-500 sm:inline">
                        • Synchronized Lesion Segmentation &amp; Caliper Lock
                      </span>
                    </div>
                    <button
                      type="button"
                      onClick={() => setShowSiOverlay((prev) => !prev)}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-slate-300 bg-white px-3 py-1.5 font-mono text-xs font-semibold text-slate-800 shadow-sm transition-colors hover:border-teal-700 hover:text-teal-800"
                    >
                      {showSiOverlay ? (
                        <>
                          <EyeOff
                            className="h-3.5 w-3.5 text-teal-700"
                            aria-hidden="true"
                          />
                          <span>Hide SI Overlay (Raw CT)</span>
                        </>
                      ) : (
                        <>
                          <Eye
                            className="h-3.5 w-3.5 text-teal-700"
                            aria-hidden="true"
                          />
                          <span>Show SI Overlay</span>
                        </>
                      )}
                    </button>
                  </div>

                  {/* 3 Dark PACS MPR Cards */}
                  <div className="grid grid-cols-1 gap-4 md:grid-cols-3">
                    {SAMPLE_CLINICAL_REPORT.orthogonalSlices.map((slice) => {
                      const isSelected = slice.plane === selectedPlane;
                      return (
                        <button
                          key={slice.plane}
                          type="button"
                          onClick={() => setSelectedPlane(slice.plane)}
                          className={`rounded-xl border p-3 text-left transition-all duration-200 hover:scale-[1.02] ${
                            isSelected
                              ? "border-teal-700 bg-teal-50/30 shadow-sm"
                              : "border-slate-200 bg-white hover:border-slate-300"
                          }`}
                        >
                          <div className="mb-2 flex items-center justify-between">
                            <span className="font-mono text-xs font-bold text-slate-900">
                              {slice.plane} Plane
                            </span>
                            <span className="font-mono text-[11px] font-medium text-teal-700">
                              {slice.sliceNumber}
                            </span>
                          </div>
                          <OrthogonalPacsViewport
                            slice={slice}
                            showSiOverlay={showSiOverlay}
                          />
                          <div className="mt-2 flex items-center justify-between font-mono text-[11px] text-slate-600">
                            <span>{slice.coordinate}</span>
                            <span className="text-slate-400">W:350 L:50</span>
                          </div>
                        </button>
                      );
                    })}
                  </div>

                  {/* Active Plane Inspection Strip */}
                  <div className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-xl border border-slate-200 bg-slate-50 px-4 py-3 font-mono text-xs text-slate-700">
                    <span>
                      <strong className="text-slate-900">
                        Active {activeSlice.plane}:
                      </strong>{" "}
                      {activeSlice.measurementNote}
                    </span>
                    <span className="font-semibold text-sky-700">
                      {activeSlice.roiHu} • {activeSlice.windowLevel}
                    </span>
                  </div>
                </motion.div>
              )}

              {activeTab === "differentials" && (
                <motion.div
                  key="differentials"
                  initial={{ opacity: 0, y: 6 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -6 }}
                  transition={{ duration: 0.2 }}
                  className="space-y-4"
                >
                  {SAMPLE_CLINICAL_REPORT.differentials.map((diff) => (
                    <div
                      key={diff.diagnosis}
                      className="rounded-xl border border-slate-200 bg-white p-4 sm:p-5"
                    >
                      <div className="flex flex-wrap items-center justify-between gap-2">
                        <span className="rounded-md bg-teal-50 px-2.5 py-1 font-mono text-[11px] font-bold text-teal-800 ring-1 ring-teal-200">
                          {diff.rank}
                        </span>
                        <span className="font-mono text-xs font-semibold text-sky-700">
                          {diff.concordance}
                        </span>
                      </div>
                      <h3 className="mt-2.5 text-base font-bold text-slate-900">
                        {diff.diagnosis}
                      </h3>
                      <p className="mt-1.5 text-sm leading-relaxed text-slate-600">
                        <strong className="font-semibold text-slate-800">
                          Imaging Evidence:
                        </strong>{" "}
                        {diff.imagingEvidence}
                      </p>
                      <p className="mt-1.5 text-xs font-medium text-slate-600">
                        <strong className="text-slate-800">
                          Clinical Correlation:
                        </strong>{" "}
                        {diff.clinicalAction}
                      </p>
                    </div>
                  ))}
                </motion.div>
              )}
            </AnimatePresence>
          </div>

          {/* Mandatory Consultant Radiologist Sign-Off Block */}
          <div className="border-t border-slate-200 bg-slate-50/90 px-5 py-4 sm:px-6">
            <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-center">
              <div className="flex items-start gap-3">
                <div className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border border-teal-200 bg-teal-50 text-teal-700">
                  <UserCheck className="h-5 w-5" aria-hidden="true" />
                </div>
                <div>
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="text-sm font-bold text-slate-900">
                      {SAMPLE_CLINICAL_REPORT.signOff.radiologistName}
                    </span>
                    <span className="rounded bg-teal-700 px-2 py-0.5 font-mono text-[11px] font-semibold text-white">
                      {SAMPLE_CLINICAL_REPORT.signOff.pmdcLicense}
                    </span>
                  </div>
                  <div className="mt-0.5 text-xs text-slate-600">
                    {SAMPLE_CLINICAL_REPORT.signOff.subspecialty} • Co-Signed{" "}
                    <span className="font-mono">
                      {SAMPLE_CLINICAL_REPORT.signOff.signedTimestamp}
                    </span>
                  </div>
                </div>
              </div>

              <div className="flex items-center gap-4">
                {/* Digital Vector Signature Preview */}
                <svg
                  viewBox="0 0 120 36"
                  className="h-8 w-24 border-b border-slate-300"
                  aria-label="Consultant Radiologist verified digital signature"
                >
                  <path
                    d="M 8 24 C 18 8, 26 28, 36 16 C 42 10, 48 26, 58 20 C 68 14, 74 26, 86 18 C 96 12, 104 22, 114 20"
                    fill="none"
                    stroke="#0F766E"
                    strokeWidth="1.7"
                    strokeLinecap="round"
                  />
                </svg>
                <div className="text-right font-mono text-[10px] text-slate-500">
                  <div className="inline-flex items-center gap-1 font-semibold text-teal-800">
                    <ShieldCheck className="h-3.5 w-3.5" aria-hidden="true" />
                    CRYPTOGRAPHICALLY SIGNED
                  </div>
                  <div>{SAMPLE_CLINICAL_REPORT.signOff.auditChecksum}</div>
                </div>
              </div>
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
