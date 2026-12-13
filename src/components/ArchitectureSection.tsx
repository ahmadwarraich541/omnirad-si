import { ArrowRight, CheckCircle2, ShieldAlert, Cpu, FileCheck2 } from "lucide-react";
import { ARCHITECTURE_LAYERS } from "@/data/clinicalData";

function LayerDiagram({ index }: { index: number }) {
  if (index === 0) {
    return (
      <svg viewBox="0 0 220 64" className="h-14 w-full" aria-hidden="true">
        <rect x="1" y="1" width="218" height="62" rx="8" fill="#F8FAFC" stroke="#E2E8F0" />
        {/* Three parallel engines converging to consensus gate */}
        {[16, 32, 48].map((y, idx) => (
          <g key={y}>
            <rect
              x="14"
              y={y - 6}
              width="58"
              height="12"
              rx="3"
              fill="#FFFFFF"
              stroke={idx === 1 ? "#0284C7" : "#0F766E"}
              strokeWidth="1.1"
            />
            <text x="43" y={y + 2.5} textAnchor="middle" fontSize="6.5" fontFamily="monospace" fill="#0F172A">
              ENGINE 0{idx + 1}
            </text>
            <path
              d={`M 72 ${y} C 94 ${y}, 102 32, 122 32`}
              fill="none"
              stroke="#0F766E"
              strokeWidth="1.2"
            />
          </g>
        ))}
        <rect x="122" y="18" width="84" height="28" rx="6" fill="#0F766E" />
        <text x="164" y="31" textAnchor="middle" fontSize="7" fontWeight="700" fontFamily="monospace" fill="#FFFFFF">
          3D CONSENSUS
        </text>
        <text x="164" y="40" textAnchor="middle" fontSize="6.5" fontFamily="monospace" fill="#CCFBF1">
          DICE ≥ 0.96
        </text>
      </svg>
    );
  }

  if (index === 1) {
    return (
      <svg viewBox="0 0 220 64" className="h-14 w-full" aria-hidden="true">
        <rect x="1" y="1" width="218" height="62" rx="8" fill="#F8FAFC" stroke="#E2E8F0" />
        <rect x="14" y="12" width="192" height="40" rx="6" fill="#FFFFFF" stroke="#0284C7" strokeWidth="1.1" />
        <text x="24" y="27" fontSize="7.5" fontWeight="700" fontFamily="monospace" fill="#0F172A">
          VOL: 1477.7 cc  |  HU: 41.0
        </text>
        <text x="24" y="41" fontSize="7" fontFamily="monospace" fill="#0284C7">
          PHYSICS BOUND: PASS • HALLUCINATION: 0
        </text>
      </svg>
    );
  }

  return (
    <svg viewBox="0 0 220 64" className="h-14 w-full" aria-hidden="true">
      <rect x="1" y="1" width="218" height="62" rx="8" fill="#F8FAFC" stroke="#E2E8F0" />
      <rect x="14" y="12" width="118" height="40" rx="6" fill="#FFFFFF" stroke="#0F766E" strokeWidth="1.1" />
      <path
        d="M 24 38 Q 36 22, 46 34 T 68 30 T 94 34"
        fill="none"
        stroke="#0F766E"
        strokeWidth="1.6"
        strokeLinecap="round"
      />
      <text x="24" y="46" fontSize="6.5" fontFamily="monospace" fill="#475569">
        PMDC CO-SIGNATURE
      </text>
      <rect x="140" y="16" width="66" height="32" rx="6" fill="#ECFDF5" stroke="#0F766E" strokeWidth="1" />
      <text x="173" y="31" textAnchor="middle" fontSize="7" fontWeight="700" fontFamily="monospace" fill="#0F766E">
        VERIFIED
      </text>
      <text x="173" y="41" textAnchor="middle" fontSize="6.5" fontFamily="monospace" fill="#065F46">
        RELEASED
      </text>
    </svg>
  );
}

const LAYER_ICONS = [Cpu, ShieldAlert, FileCheck2];

export function ArchitectureSection() {
  return (
    <section
      id="superintelligence"
      className="border-b border-slate-200 bg-white py-16 sm:py-20"
    >
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
        <div className="max-w-3xl">
          <div className="font-mono text-xs font-semibold uppercase tracking-widest text-teal-700">
            3-Layer Diagnostic Architecture
          </div>
          <h2 className="mt-2.5 text-2xl font-bold tracking-tight text-slate-900 sm:text-4xl">
            How Our Superintelligence Delivers Unmatched Precision
          </h2>
          <p className="mt-3 text-base leading-relaxed text-slate-600">
            Unlike unverified single-model tools, {`omniRAD SI`} enforces a
            three-stage clinical pipeline combining Multi-Model 3D Volumetric
            Consensus, Deterministic Quantitative Guardrails, and mandatory
            Consultant Radiologist sign-off.
          </p>
        </div>

        {/* 3-Layer Horizontal Pipeline */}
        <div className="mt-10 grid grid-cols-1 gap-6 lg:grid-cols-3">
          {ARCHITECTURE_LAYERS.map((layer, index) => {
            const Icon = LAYER_ICONS[index] ?? Cpu;
            return (
              <div key={layer.layerNumber} className="relative flex flex-col">
                <div className="flex h-full flex-col justify-between rounded-2xl border border-slate-200 bg-white p-6 shadow-sm">
                  <div>
                    <div className="flex items-center justify-between gap-2">
                      <span className="inline-flex items-center gap-1.5 font-mono text-xs font-bold tracking-wider text-teal-700">
                        <Icon className="h-4 w-4" aria-hidden="true" />
                        {layer.layerNumber}
                      </span>
                      <span className="rounded-md bg-slate-100 px-2.5 py-1 font-mono text-[11px] font-semibold text-slate-700">
                        {layer.metricBadge}
                      </span>
                    </div>

                    <h3 className="mt-4 text-lg font-bold text-slate-900">
                      {layer.title}
                    </h3>
                    <div className="text-xs font-semibold text-sky-700">
                      {layer.subtitle}
                    </div>

                    <div className="mt-4">
                      <LayerDiagram index={index} />
                    </div>

                    <p className="mt-4 text-sm leading-relaxed text-slate-600">
                      {layer.description}
                    </p>
                  </div>

                  <ul className="mt-5 space-y-2 border-t border-slate-200 pt-4">
                    {layer.controls.map((control) => (
                      <li
                        key={control}
                        className="flex items-center gap-2 text-xs font-medium text-slate-700"
                      >
                        <CheckCircle2
                          className="h-3.5 w-3.5 shrink-0 text-teal-700"
                          aria-hidden="true"
                        />
                        <span>{control}</span>
                      </li>
                    ))}
                  </ul>
                </div>

                {/* Desktop pipeline connector */}
                {index < ARCHITECTURE_LAYERS.length - 1 && (
                  <div
                    aria-hidden="true"
                    className="pointer-events-none absolute -right-4 top-1/2 z-10 hidden -translate-y-1/2 rounded-full border border-slate-200 bg-white p-1.5 text-teal-700 shadow-sm lg:flex"
                  >
                    <ArrowRight className="h-4 w-4" />
                  </div>
                )}
              </div>
            );
          })}
        </div>

        {/* Deterministic Verification Summary Strip */}
        <div className="mt-8 grid grid-cols-1 gap-4 rounded-2xl border border-slate-200 bg-slate-50 p-5 sm:grid-cols-3">
          <div className="border-b border-slate-200 pb-3 sm:border-b-0 sm:border-r sm:pb-0 sm:pr-4">
            <div className="font-mono text-xs font-semibold text-slate-500">
              AUTONOMOUS UNVERIFIED RELEASE
            </div>
            <div className="mt-1 font-mono text-2xl font-bold text-slate-900">
              0.0%
            </div>
          </div>
          <div className="border-b border-slate-200 pb-3 sm:border-b-0 sm:border-r sm:pb-0 sm:pr-4">
            <div className="font-mono text-xs font-semibold text-slate-500">
              PHYSICS &amp; GEOMETRY AUDIT
            </div>
            <div className="mt-1 font-mono text-2xl font-bold text-teal-700">
              100% Deterministic
            </div>
          </div>
          <div>
            <div className="font-mono text-xs font-semibold text-slate-500">
              PMDC CONSULTANT CO-SIGN
            </div>
            <div className="mt-1 font-mono text-2xl font-bold text-sky-700">
              Mandatory Gate
            </div>
          </div>
        </div>
      </div>
    </section>
  );
}
