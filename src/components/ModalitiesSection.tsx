import { Check, Clock } from "lucide-react";
import { MODALITY_CARDS, type ModalityCardData } from "@/data/clinicalData";

function ModalityMiniGraphic({ id }: { id: ModalityCardData["id"] }) {
  if (id === "ct") {
    return (
      <svg
        viewBox="0 0 220 68"
        className="h-16 w-full"
        aria-hidden="true"
      >
        <rect
          x="1"
          y="1"
          width="218"
          height="66"
          rx="8"
          fill="#F8FAFC"
          stroke="#E2E8F0"
        />
        <line x1="16" y1="50" x2="204" y2="50" stroke="#CBD5E1" strokeWidth="1" />
        {/* Multi-phase HU enhancement curve */}
        <path
          d="M 20 46 C 48 45, 62 18, 88 18 C 118 18, 134 28, 162 32 C 180 34, 192 36, 200 37"
          fill="none"
          stroke="#0F766E"
          strokeWidth="2.2"
          strokeLinecap="round"
        />
        <path
          d="M 20 46 C 52 46, 70 36, 95 32 C 122 28, 152 38, 200 41"
          fill="none"
          stroke="#0284C7"
          strokeWidth="1.6"
          strokeDasharray="4 3"
        />
        <circle cx="88" cy="18" r="3.5" fill="#0F766E" />
        <circle cx="162" cy="32" r="3" fill="#0284C7" />
        <text x="18" y="16" fontSize="8" fontFamily="monospace" fill="#475569">
          HU ENHANCEMENT CURVE
        </text>
        <text x="150" y="60" fontSize="7.5" fontFamily="monospace" fill="#0F766E">
          NON • ART • PV
        </text>
      </svg>
    );
  }

  if (id === "mri") {
    return (
      <svg
        viewBox="0 0 220 68"
        className="h-16 w-full"
        aria-hidden="true"
      >
        <rect
          x="1"
          y="1"
          width="218"
          height="66"
          rx="8"
          fill="#F8FAFC"
          stroke="#E2E8F0"
        />
        {[
          { x: 14, label: "T1", stroke: "#64748B", fill: "rgba(100,116,139,0.08)" },
          { x: 64, label: "T2", stroke: "#0F766E", fill: "rgba(15,118,110,0.09)" },
          { x: 114, label: "FLAIR", stroke: "#0284C7", fill: "rgba(2,132,199,0.09)" },
          { x: 164, label: "DWI", stroke: "#0F766E", fill: "rgba(15,118,110,0.16)" },
        ].map((seq, i) => (
          <g key={seq.label}>
            <rect
              x={seq.x}
              y="12"
              width="42"
              height="44"
              rx="6"
              fill="#FFFFFF"
              stroke={seq.stroke}
              strokeWidth="1.2"
            />
            <ellipse
              cx={seq.x + 21}
              cy="31"
              rx="12"
              ry="14"
              fill={seq.fill}
              stroke={seq.stroke}
              strokeWidth="1"
            />
            {i === 3 && (
              <circle cx={seq.x + 25} cy="27" r="3" fill="#0284C7" />
            )}
            <text
              x={seq.x + 21}
              y="52"
              textAnchor="middle"
              fontSize="7"
              fontWeight="700"
              fontFamily="monospace"
              fill="#0F172A"
            >
              {seq.label}
            </text>
          </g>
        ))}
      </svg>
    );
  }

  return (
    <svg
      viewBox="0 0 220 68"
      className="h-16 w-full"
      aria-hidden="true"
    >
      <rect
        x="1"
        y="1"
        width="218"
        height="66"
        rx="8"
        fill="#F8FAFC"
        stroke="#E2E8F0"
      />
      <ellipse
        cx="62"
        cy="34"
        rx="38"
        ry="22"
        fill="#FFFFFF"
        stroke="#CBD5E1"
        strokeWidth="1.2"
      />
      <circle
        cx="52"
        cy="32"
        r="12"
        fill="rgba(2,132,199,0.1)"
        stroke="#0284C7"
        strokeWidth="1"
        strokeDasharray="3 2"
      />
      <circle
        cx="52"
        cy="32"
        r="7"
        fill="rgba(15,118,110,0.22)"
        stroke="#0F766E"
        strokeWidth="1.4"
      />
      <circle cx="52" cy="32" r="2.8" fill="#0284C7" />
      <text x="114" y="25" fontSize="8" fontWeight="700" fontFamily="monospace" fill="#0F172A">
        SUVmax 8.4
      </text>
      <text x="114" y="38" fontSize="7.5" fontFamily="monospace" fill="#0F766E">
        MTV: 18.6 cc
      </text>
      <text x="114" y="50" fontSize="7.5" fontFamily="monospace" fill="#0284C7">
        TLG: 112.4 g
      </text>
    </svg>
  );
}

export function ModalitiesSection() {
  return (
    <section
      id="modalities"
      className="border-b border-slate-200 bg-white py-16 sm:py-20"
    >
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
        <div className="max-w-3xl">
          <div className="font-mono text-xs font-semibold uppercase tracking-widest text-teal-700">
            Full-Spectrum Modality Coverage
          </div>
          <h2 className="mt-2.5 text-2xl font-bold tracking-tight text-slate-900 sm:text-4xl">
            Precision Quantitative Diagnostics Across CT, MRI &amp; PET/CT
          </h2>
          <p className="mt-3 text-base leading-relaxed text-slate-600">
            Dedicated multi-modal diagnostic pipelines engineered for volumetric
            repeatability, calibrated physics biomarkers, and subspecialist
            Consultant Radiologist verification.
          </p>
        </div>

        <div className="mt-10 grid grid-cols-1 gap-6 lg:grid-cols-3">
          {MODALITY_CARDS.map((card) => (
            <article
              key={card.id}
              className="flex flex-col justify-between rounded-2xl border border-slate-200 bg-white p-6 shadow-sm transition-all hover:border-teal-600/40 hover:shadow-md"
            >
              <div>
                <div className="flex items-center justify-between gap-2">
                  <span className="rounded-md bg-teal-50 px-2.5 py-1 font-mono text-xs font-semibold text-teal-800 ring-1 ring-teal-200">
                    {card.id.toUpperCase()}
                  </span>
                  <span className="inline-flex items-center gap-1 font-mono text-[11px] font-medium text-slate-500">
                    <Clock className="h-3.5 w-3.5 text-sky-600" aria-hidden="true" />
                    {card.turnaround}
                  </span>
                </div>

                <h3 className="mt-4 text-xl font-bold text-slate-900">
                  {card.title}
                </h3>
                <p className="mt-1 text-sm font-medium text-slate-600">
                  {card.subtitle}
                </p>

                <div className="mt-4">
                  <ModalityMiniGraphic id={card.id} />
                </div>

                <div className="mt-3 rounded-lg border border-slate-200 bg-slate-50 px-3 py-1.5 font-mono text-[11px] font-medium text-slate-700">
                  {card.protocolTag}
                </div>

                <ul className="mt-5 space-y-2.5">
                  {card.capabilities.map((cap) => (
                    <li
                      key={cap}
                      className="flex items-start gap-2.5 text-sm leading-relaxed text-slate-700"
                    >
                      <Check
                        className="mt-0.5 h-4 w-4 shrink-0 text-teal-700"
                        aria-hidden="true"
                      />
                      <span>{cap}</span>
                    </li>
                  ))}
                </ul>
              </div>

              <div className="mt-6 flex flex-wrap gap-1.5 border-t border-slate-200 pt-4">
                {card.biomarkers.map((marker) => (
                  <span
                    key={marker}
                    className="rounded-md border border-slate-200 bg-slate-50 px-2.5 py-1 font-mono text-[11px] font-medium text-slate-700"
                  >
                    {marker}
                  </span>
                ))}
              </div>
            </article>
          ))}
        </div>
      </div>
    </section>
  );
}
