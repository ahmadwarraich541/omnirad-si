import { ShieldCheck } from "lucide-react";
import { BRAND } from "@/config/brand";

export function Footer() {
  return (
    <footer className="bg-white py-12 text-slate-600">
      <div className="mx-auto max-w-7xl px-4 sm:px-6 lg:px-8">
        <div className="grid grid-cols-1 gap-8 border-b border-slate-200 pb-10 md:grid-cols-12">
          {/* Brand Summary */}
          <div className="md:col-span-5">
            <div className="flex items-center gap-2.5">
              <span className="text-lg font-bold tracking-tight text-slate-900">
                omniRAD <span className="text-teal-700">SI</span>
              </span>
              <span className="rounded bg-teal-50 px-2 py-0.5 font-mono text-[11px] font-semibold text-teal-800 ring-1 ring-teal-200">
                {BRAND.drapRegNumber}
              </span>
            </div>
            <p className="mt-3 max-w-sm text-sm leading-relaxed text-slate-600">
              {BRAND.tagline}. Deterministic Quantitative Diagnostic Intelligence
              for CT, MRI, and PET/CT.
            </p>
            <div className="mt-4 inline-flex items-center gap-1.5 font-mono text-xs font-medium text-teal-800">
              <ShieldCheck className="h-4 w-4 text-teal-700" aria-hidden="true" />
              <span>{BRAND.drapStatus}</span>
            </div>
          </div>

          {/* Quick Navigation */}
          <div className="md:col-span-3">
            <div className="font-mono text-xs font-bold uppercase tracking-wider text-slate-900">
              Platform
            </div>
            <ul className="mt-3 space-y-2 text-sm">
              {BRAND.navLinks.map((link) => (
                <li key={link.label}>
                  <a
                    href={link.href}
                    className="transition-colors hover:text-teal-700"
                  >
                    {link.label}
                  </a>
                </li>
              ))}
              <li>
                <a
                  href="#sample-report"
                  className="transition-colors hover:text-teal-700"
                >
                  Sample Clinical Report
                </a>
              </li>
            </ul>
          </div>

          {/* Modality List & Direct Contacts */}
          <div className="md:col-span-4">
            <div className="font-mono text-xs font-bold uppercase tracking-wider text-slate-900">
              Covered Modalities
            </div>
            <ul className="mt-3 space-y-1.5 text-sm">
              <li>CT Scan (Non-Contrast, Arterial, Portal Venous)</li>
              <li>MRI (T1, T2, FLAIR, DWI, Contrast-Enhanced)</li>
              <li>PET/CT (Oncology SUVmax, MTV, TLG Staging)</li>
            </ul>
            <div className="mt-4 space-y-1 font-mono text-xs text-slate-500">
              <div>Patients: {BRAND.clinicalEmail}</div>
              <div>Hospitals &amp; Labs: {BRAND.enterpriseEmail}</div>
            </div>
          </div>
        </div>

        {/* Mandatory Regulatory Disclaimer & Copyright */}
        <div className="mt-6 flex flex-col justify-between gap-3 text-xs text-slate-500 sm:flex-row sm:items-center">
          <p className="font-medium text-slate-700">{BRAND.footerDisclaimer}</p>
          <p className="font-mono">
            © {new Date().getFullYear()} {BRAND.brandName} ({BRAND.domain}). All
            rights reserved.
          </p>
        </div>
      </div>
    </footer>
  );
}
