"use client";

import { useState } from "react";
import Image from "next/image";
import { motion, AnimatePresence } from "framer-motion";
import {
  CheckCircle2,
  ShieldCheck,
  Crosshair,
  Activity,
  Layers,
} from "lucide-react";
import {
  VISUALIZER_MODALITIES,
  type VisualizerModalityId,
  type VisualizerModalitySpec,
} from "@/data/clinicalData";

const MODALITY_TABS: VisualizerModalityId[] = [
  "triphasic-ct",
  "multi-mri",
  "oncology-pet-ct",
];

function buildOrganicContourPath(
  cx: number,
  cy: number,
  rx: number,
  ry: number
): string {
  // Smooth anatomical closed Bezier contour around the focal lesion
  const topY = cy - ry;
  const bottomY = cy + ry;
  const leftX = cx - rx;
  const rightX = cx + rx;

  return [
    `M ${cx} ${topY}`,
    `C ${cx + rx * 0.62} ${topY - ry * 0.08}, ${rightX + rx * 0.08} ${cy - ry * 0.55}, ${rightX} ${cy}`,
    `C ${rightX - rx * 0.05} ${cy + ry * 0.62}, ${cx + rx * 0.55} ${bottomY + ry * 0.06}, ${cx} ${bottomY}`,
    `C ${cx - rx * 0.6} ${bottomY - ry * 0.06}, ${leftX - rx * 0.08} ${cy + ry * 0.52}, ${leftX} ${cy}`,
    `C ${leftX + rx * 0.04} ${cy - ry * 0.58}, ${cx - rx * 0.52} ${topY + ry * 0.06}, ${cx} ${topY} Z`,
  ].join(" ");
}

function PacsLesionOverlay({
  spec,
  showOverlay,
}: {
  spec: VisualizerModalitySpec;
  showOverlay: boolean;
}) {
  const isAmber = spec.overlayTheme === "amber";
  const strokePrimary = isAmber ? "#F59E0B" : "#06B6D4";
  const strokeSecondary = isAmber ? "#EF4444" : "#14B8A6";
  const fillGlow = isAmber
    ? "rgba(245, 158, 11, 0.16)"
    : "rgba(6, 182, 212, 0.16)";

  const { cx, cy, rx, ry, elbowX, elbowY, badgeSide } = spec.lesionCoords;
  const contourPath = buildOrganicContourPath(cx, cy, rx, ry);

  const lineStartX = badgeSide === "right" ? cx + rx * 0.72 : cx - rx * 0.72;
  const lineStartY = cy - ry * 0.72;
  const badgeEdgeX = badgeSide === "right" ? 58 : 42;

  return (
    <div className="relative mx-auto aspect-square w-full max-w-[380px] select-none overflow-hidden rounded-xl bg-[#05080D]">
      {/* Authentic Hospital PACS Scan Image */}
      <Image
        src={spec.imageSrc}
        alt={`${spec.studyTitle} diagnostic scan`}
        fill
        priority
        sizes="(max-width: 768px) 92vw, 380px"
        className="object-cover"
      />

      {/* Subtle Edge Vignette so image blends seamlessly into #05080D viewport */}
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0 shadow-[inset_0_0_28px_12px_#05080D]"
      />

      {/* Translucent 1px Laser Scan Sweep Line */}
      {showOverlay && (
        <motion.div
          aria-hidden="true"
          initial={{ top: "4%", opacity: 0 }}
          animate={{
            top: ["4%", "96%", "4%"],
            opacity: [0, 0.75, 0.75, 0],
          }}
          transition={{
            duration: 4.6,
            repeat: Infinity,
            ease: "easeInOut",
          }}
          className="pointer-events-none absolute inset-x-0 z-10 h-px"
          style={{
            background: isAmber
              ? "linear-gradient(90deg, transparent 5%, rgba(245,158,11,0.85) 50%, transparent 95%)"
              : "linear-gradient(90deg, transparent 5%, rgba(20,184,166,0.9) 50%, transparent 95%)",
            boxShadow: isAmber
              ? "0 0 8px rgba(245,158,11,0.65)"
              : "0 0 8px rgba(6,182,212,0.7)",
          }}
        />
      )}

      {/* Precision SVG Overlay: Orbiting Robotic Gantry Ring + Pulsing Lesion Contour + Calipers */}
      <svg
        viewBox="0 0 100 100"
        className="pointer-events-none absolute inset-0 z-20 h-full w-full"
        aria-hidden="true"
      >
        {/* Static Robotic Gantry Outer Calibration Ring */}
        <circle
          cx="50"
          cy="50"
          r="46.5"
          fill="none"
          stroke="rgba(148, 163, 184, 0.18)"
          strokeWidth="0.35"
        />
        {Array.from({ length: 36 }).map((_, idx) => {
          const rad = (idx * 10 * Math.PI) / 180;
          const rIn = idx % 3 === 0 ? 44.2 : 45.2;
          const rOut = 46.4;
          return (
            <line
              key={idx}
              x1={50 + Math.cos(rad) * rIn}
              y1={50 + Math.sin(rad) * rIn}
              x2={50 + Math.cos(rad) * rOut}
              y2={50 + Math.sin(rad) * rOut}
              stroke={idx % 9 === 0 ? strokeSecondary : "rgba(148, 163, 184, 0.35)"}
              strokeWidth={idx % 9 === 0 ? "0.45" : "0.25"}
            />
          );
        })}

        {/* Orbiting Robotic Calibration Arcs */}
        <motion.g
          animate={{ rotate: 360 }}
          transition={{ duration: 32, repeat: Infinity, ease: "linear" }}
          style={{ transformOrigin: "50px 50px" }}
        >
          <path
            d="M 16 20 A 45 45 0 0 1 42 5.7"
            fill="none"
            stroke={strokePrimary}
            strokeOpacity="0.65"
            strokeWidth="0.7"
            strokeLinecap="round"
          />
          <path
            d="M 84 80 A 45 45 0 0 1 58 94.3"
            fill="none"
            stroke={strokeSecondary}
            strokeOpacity="0.65"
            strokeWidth="0.7"
            strokeLinecap="round"
          />
          <circle cx="50" cy="5" r="0.8" fill={strokePrimary} />
          <circle cx="50" cy="95" r="0.8" fill={strokeSecondary} />
        </motion.g>

        {/* Anatomical Orientation Markers */}
        <text x="50" y="3.5" textAnchor="middle" fontSize="2.7" fontWeight="700" fill="#94A3B8" fontFamily="monospace">
          A
        </text>
        <text x="50" y="98.2" textAnchor="middle" fontSize="2.7" fontWeight="700" fill="#94A3B8" fontFamily="monospace">
          P
        </text>
        <text x="2.2" y="51" textAnchor="middle" fontSize="2.7" fontWeight="700" fill="#94A3B8" fontFamily="monospace">
          R
        </text>
        <text x="97.8" y="51" textAnchor="middle" fontSize="2.7" fontWeight="700" fill="#94A3B8" fontFamily="monospace">
          L
        </text>

        {showOverlay && (
          <g>
            {/* Expanding Concentric Radar Ripple Ring */}
            <motion.ellipse
              cx={cx}
              cy={cy}
              rx={rx}
              ry={ry}
              fill="none"
              stroke={strokePrimary}
              strokeWidth="0.45"
              initial={{ scale: 0.95, opacity: 0.8 }}
              animate={{ scale: [0.95, 1.95], opacity: [0.8, 0] }}
              transition={{
                duration: 2.4,
                repeat: Infinity,
                ease: "easeOut",
              }}
              style={{ transformOrigin: `${cx}px ${cy}px` }}
            />

            {/* Continuous Breathing / Pulse Lesion Contour */}
            <motion.path
              d={contourPath}
              fill={fillGlow}
              stroke={strokePrimary}
              strokeWidth="0.65"
              animate={{ opacity: [0.35, 0.85, 0.35] }}
              transition={{
                duration: 2.4,
                repeat: Infinity,
                ease: "easeInOut",
              }}
            />

            {/* Precision Orthogonal Measurement Caliper Crosshairs (+) */}
            <g stroke={strokePrimary} strokeWidth="0.42" strokeOpacity="0.92">
              <line x1={cx - rx - 2.6} y1={cy} x2={cx + rx + 2.6} y2={cy} />
              <line x1={cx} y1={cy - ry - 2.6} x2={cx} y2={cy + ry + 2.6} />
              {/* Caliper endpoint ticks */}
              <line x1={cx - rx} y1={cy - 1.1} x2={cx - rx} y2={cy + 1.1} />
              <line x1={cx + rx} y1={cy - 1.1} x2={cx + rx} y2={cy + 1.1} />
              <line x1={cx - 1.1} y1={cy - ry} x2={cx + 1.1} y2={cy - ry} />
              <line x1={cx - 1.1} y1={cy + ry} x2={cx + 1.1} y2={cy + ry} />
            </g>
            <circle cx={cx} cy={cy} r="0.7" fill="#FFFFFF" />

            {/* Crisp SVG Leader Line to Frosted Telemetry Callout */}
            <polyline
              points={`${lineStartX},${lineStartY} ${elbowX},${elbowY} ${badgeEdgeX},${elbowY}`}
              fill="none"
              stroke={strokePrimary}
              strokeWidth="0.48"
              strokeOpacity="0.9"
            />
            <circle cx={lineStartX} cy={lineStartY} r="0.8" fill={strokePrimary} />
          </g>
        )}
      </svg>

      {/* Frosted Dark-Glass Quantitative Telemetry Callout Badge */}
      {showOverlay && (
        <motion.div
          key={`${spec.id}-callout`}
          initial={{ opacity: 0, y: -4 }}
          animate={{ opacity: 1, y: 0 }}
          transition={{ duration: 0.25 }}
          className={`pointer-events-none absolute top-[6.5%] z-30 rounded-lg border px-2.5 py-1.5 backdrop-blur-md bg-slate-950/80 shadow-lg ${
            spec.lesionCoords.badgeSide === "right" ? "right-[3.5%]" : "left-[3.5%]"
          } ${isAmber ? "border-amber-400/50" : "border-cyan-400/50"}`}
        >
          <div className="flex items-center gap-1.5 font-mono text-[10px] font-bold tracking-tight text-white sm:text-[11px]">
            <span
              className={`h-1.5 w-1.5 rounded-full ${
                isAmber ? "bg-amber-400" : "bg-cyan-400"
              }`}
            />
            <span>{spec.calloutHeadline}</span>
          </div>
          <div
            className={`mt-0.5 font-mono text-[9.5px] font-medium sm:text-[10px] ${
              isAmber ? "text-amber-300" : "text-cyan-300"
            }`}
          >
            {spec.calloutSubline}
          </div>
        </motion.div>
      )}
    </div>
  );
}

export function RoboticVolumetricVisualizer() {
  const [activeModality, setActiveModality] =
    useState<VisualizerModalityId>("triphasic-ct");
  const [showSiOverlay, setShowSiOverlay] = useState(true);

  const spec = VISUALIZER_MODALITIES[activeModality];

  return (
    <div className="relative rounded-2xl border border-slate-200 bg-white p-4 shadow-sm sm:p-5">
      {/* Instrument Top Header (Clinical White Shell) */}
      <div className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-200 pb-3.5">
        <div className="flex items-center gap-2">
          <span className="inline-flex h-2.5 w-2.5 rounded-full bg-teal-600" />
          <span className="font-mono text-xs font-semibold uppercase tracking-wider text-slate-800">
            Robotic 3D Volumetric Console
          </span>
        </div>
        <div className="flex items-center gap-2">
          <button
            type="button"
            onClick={() => setShowSiOverlay((prev) => !prev)}
            className="inline-flex items-center gap-1.5 rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1 font-mono text-[11px] font-medium text-slate-700 transition-colors hover:border-teal-600/40 hover:text-teal-800"
          >
            <Layers className="h-3.5 w-3.5 text-teal-700" aria-hidden="true" />
            {showSiOverlay ? "SI Overlay: ON" : "SI Overlay: OFF"}
          </button>
          <span className="rounded-md bg-teal-50 px-2 py-1 font-mono text-[11px] font-semibold text-teal-800 ring-1 ring-teal-200">
            SI ENGINE v4.2
          </span>
        </div>
      </div>

      {/* 3 Modality Tabs */}
      <div
        role="tablist"
        aria-label="Diagnostic imaging modalities"
        className="mt-3.5 grid grid-cols-3 gap-1.5 rounded-xl border border-slate-200 bg-slate-50 p-1"
      >
        {MODALITY_TABS.map((tabId) => {
          const tabSpec = VISUALIZER_MODALITIES[tabId];
          const isActive = activeModality === tabId;
          return (
            <button
              key={tabId}
              role="tab"
              type="button"
              aria-selected={isActive}
              onClick={() => setActiveModality(tabId)}
              className={`relative rounded-lg px-2.5 py-2 text-xs font-semibold transition-colors sm:text-sm ${
                isActive
                  ? "text-teal-900"
                  : "text-slate-600 hover:text-slate-900"
              }`}
            >
              {isActive && (
                <motion.span
                  layoutId="hero-visualizer-tab"
                  transition={{ type: "spring", stiffness: 380, damping: 32 }}
                  className="absolute inset-0 rounded-lg border border-slate-200 bg-white shadow-sm"
                />
              )}
              <span className="relative z-10">{tabSpec.tabLabel}</span>
            </button>
          );
        })}
      </div>

      {/* Study Metadata Ribbon */}
      <div className="mt-3 flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-200 bg-slate-50/70 px-3 py-2 font-mono text-[11px] text-slate-600">
        <span className="font-semibold text-slate-800">{spec.protocolCode}</span>
        <span>{spec.sliceCoord}</span>
      </div>

      {/* Authentic Dark PACS Monitor Viewport (#05080D) */}
      <div className="relative mt-3 overflow-hidden rounded-xl border border-slate-800 bg-[#05080D] p-3 sm:p-4">
        <div className="flex items-center justify-between font-mono text-[10px] uppercase tracking-wider text-slate-400">
          <span>{spec.gantryAngle}</span>
          <span className="inline-flex items-center gap-1 text-teal-400">
            <Crosshair className="h-3 w-3" aria-hidden="true" />
            ISO-CENTER LOCKED
          </span>
        </div>

        <AnimatePresence mode="wait">
          <motion.div
            key={activeModality}
            initial={{ opacity: 0, scale: 0.985 }}
            animate={{ opacity: 1, scale: 1 }}
            exit={{ opacity: 0, scale: 0.985 }}
            transition={{ duration: 0.25 }}
            className="my-2"
          >
            <PacsLesionOverlay spec={spec} showOverlay={showSiOverlay} />
          </motion.div>
        </AnimatePresence>

        {/* Sequence Badges & Consensus inside Dark PACS Footer */}
        <div className="mt-1 flex flex-wrap items-center justify-between gap-2 border-t border-slate-800/90 pt-2.5">
          <div className="flex flex-wrap gap-1.5">
            {spec.sequenceBadges.map((badge) => (
              <span
                key={badge}
                className="rounded border border-slate-800 bg-slate-900/90 px-2 py-0.5 font-mono text-[10px] font-medium text-slate-300"
              >
                {badge}
              </span>
            ))}
          </div>
          <span className="inline-flex items-center gap-1 font-mono text-[10px] font-semibold text-teal-400">
            <Activity className="h-3 w-3 text-teal-400" aria-hidden="true" />
            {spec.consensusStatus}
          </span>
        </div>
      </div>

      {/* Live Quantitative Telemetry Cards */}
      <div className="mt-3.5 grid grid-cols-3 gap-2.5">
        {spec.telemetryCards.map((card) => {
          const accentBorder =
            card.accent === "teal"
              ? "border-teal-200 bg-teal-50/40"
              : card.accent === "cyan"
              ? "border-sky-200 bg-sky-50/40"
              : "border-slate-200 bg-slate-50/70";
          const valueColor =
            card.accent === "teal"
              ? "text-teal-800"
              : card.accent === "cyan"
              ? "text-sky-700"
              : "text-slate-900";

          return (
            <div
              key={card.label}
              className={`rounded-xl border p-2.5 transition-colors ${accentBorder}`}
            >
              <div className="text-[11px] font-medium text-slate-600">
                {card.label}
              </div>
              <div
                className={`mt-1 font-mono text-sm font-bold sm:text-base ${valueColor}`}
              >
                {card.value}
                {card.unit && (
                  <span className="ml-1 text-[11px] font-medium text-slate-500">
                    {card.unit}
                  </span>
                )}
              </div>
            </div>
          );
        })}
      </div>

      {/* Consultant Radiologist Verification Sign-Off Bar */}
      <div className="mt-3.5 flex flex-wrap items-center justify-between gap-2 rounded-xl border border-teal-200 bg-teal-50/60 px-3.5 py-2.5">
        <div className="flex items-center gap-2">
          <CheckCircle2
            className="h-4 w-4 shrink-0 text-teal-700"
            aria-hidden="true"
          />
          <div>
            <div className="text-xs font-bold text-teal-900">
              Status: {spec.verificationStatus}
            </div>
            <div className="text-[11px] text-teal-800/90">
              {spec.reviewerLabel}
            </div>
          </div>
        </div>
        <span className="inline-flex items-center gap-1 rounded-md bg-white px-2.5 py-1 font-mono text-[11px] font-semibold text-slate-800 ring-1 ring-teal-200">
          <ShieldCheck className="h-3.5 w-3.5 text-teal-700" aria-hidden="true" />
          PMDC Co-Signed
        </span>
      </div>
    </div>
  );
}
