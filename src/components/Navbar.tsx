"use client";

import { useState } from "react";
import { Menu, X, ShieldCheck, Stethoscope, ArrowRight } from "lucide-react";
import { BRAND } from "@/config/brand";

interface NavbarProps {
  onSelectAudience: (audience: "patients" | "hospitals") => void;
  onSelectContact: (tab: "patient" | "enterprise") => void;
}

export function Navbar({ onSelectAudience, onSelectContact }: NavbarProps) {
  const [mobileMenuOpen, setMobileMenuOpen] = useState(false);

  const handleNavClick = (
    href: string,
    audienceTarget?: "patients" | "hospitals"
  ) => {
    if (audienceTarget) {
      onSelectAudience(audienceTarget);
    }
    setMobileMenuOpen(false);
    const el = document.querySelector(href);
    if (el) {
      el.scrollIntoView({ behavior: "smooth" });
    }
  };

  const handleCtaClick = (tab: "patient" | "enterprise") => {
    onSelectContact(tab);
    setMobileMenuOpen(false);
    const el = document.querySelector("#contact");
    if (el) {
      el.scrollIntoView({ behavior: "smooth" });
    }
  };

  return (
    <>
      {/* Top Regulatory & Trust Strip */}
      <div className="border-b border-slate-200 bg-slate-50/90 text-xs text-slate-600">
        <div className="mx-auto flex max-w-7xl flex-wrap items-center justify-between gap-2 px-4 py-2 sm:px-6 lg:px-8">
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1">
            <span className="inline-flex items-center gap-1.5 font-medium text-teal-800">
              <ShieldCheck className="h-3.5 w-3.5 text-teal-700" aria-hidden="true" />
              <span>{BRAND.drapStatus}</span>
              <span className="rounded bg-teal-50 px-1.5 py-0.5 font-mono text-[11px] font-semibold text-teal-700 ring-1 ring-teal-200">
                {BRAND.drapRegNumber}
              </span>
            </span>
            <span className="hidden h-3 w-px bg-slate-300 sm:inline-block" aria-hidden="true" />
            <span className="hidden items-center gap-1.5 text-slate-700 sm:inline-flex">
              <Stethoscope className="h-3.5 w-3.5 text-sky-600" aria-hidden="true" />
              PMDC Consultant Radiologist Verified
            </span>
          </div>
          <div className="flex items-center gap-3 font-mono text-[11px] font-medium tracking-wide text-slate-600">
            <span>CT</span>
            <span className="text-slate-300">|</span>
            <span>MRI</span>
            <span className="text-slate-300">|</span>
            <span>PET-CT</span>
          </div>
        </div>
      </div>

      {/* Sticky Glassmorphic Clinical Navbar */}
      <header className="sticky top-0 z-50 border-b border-slate-200 bg-white/90 backdrop-blur-md">
        <nav
          aria-label="Primary navigation"
          className="mx-auto flex max-w-7xl items-center justify-between px-4 py-3.5 sm:px-6 lg:px-8"
        >
          {/* Brand Logo */}
          <a
            href="#top"
            className="group flex items-center gap-2.5 focus:outline-none focus-visible:ring-2 focus-visible:ring-teal-700 focus-visible:ring-offset-2"
          >
            <div className="relative flex h-9 w-9 items-center justify-center rounded-lg border border-slate-200 bg-slate-50 transition-colors group-hover:border-teal-600/40">
              <svg
                viewBox="0 0 36 36"
                className="h-6 w-6"
                fill="none"
                aria-hidden="true"
              >
                <circle
                  cx="18"
                  cy="18"
                  r="14"
                  stroke="#0F766E"
                  strokeWidth="1.75"
                  strokeDasharray="6 3"
                />
                <circle
                  cx="18"
                  cy="18"
                  r="9"
                  stroke="#0284C7"
                  strokeWidth="1.5"
                />
                <circle cx="18" cy="18" r="2.75" fill="#0F766E" />
                <line x1="18" y1="2" x2="18" y2="7" stroke="#0F172A" strokeWidth="1.4" />
                <line x1="18" y1="29" x2="18" y2="34" stroke="#0F172A" strokeWidth="1.4" />
                <line x1="2" y1="18" x2="7" y2="18" stroke="#0F172A" strokeWidth="1.4" />
                <line x1="29" y1="18" x2="34" y2="18" stroke="#0F172A" strokeWidth="1.4" />
              </svg>
            </div>
            <div className="flex flex-col">
              <span className="text-lg font-bold tracking-tight text-slate-900">
                omniRAD <span className="text-teal-700">SI</span>
              </span>
              <span className="font-mono text-[10px] font-medium uppercase tracking-widest text-slate-500">
                Radiology Superintelligence
              </span>
            </div>
          </a>

          {/* Desktop Navigation Links */}
          <div className="hidden items-center gap-7 lg:flex">
            {BRAND.navLinks.map((item) => (
              <button
                key={item.label}
                type="button"
                onClick={() => handleNavClick(item.href, item.audienceTarget)}
                className="text-sm font-medium text-slate-600 transition-colors hover:text-teal-700 focus:outline-none focus-visible:text-teal-700"
              >
                {item.label}
              </button>
            ))}
          </div>

          {/* Desktop Dual CTAs */}
          <div className="hidden items-center gap-3 lg:flex">
            <button
              type="button"
              onClick={() => handleCtaClick("patient")}
              className="rounded-lg border border-slate-300 bg-white px-4 py-2 text-sm font-semibold text-slate-800 transition-all hover:border-teal-700 hover:text-teal-800 focus:outline-none focus-visible:ring-2 focus-visible:ring-teal-700"
            >
              Submit a Scan
            </button>
            <button
              type="button"
              onClick={() => handleCtaClick("enterprise")}
              className="inline-flex items-center gap-1.5 rounded-lg bg-teal-700 px-4 py-2 text-sm font-semibold text-white shadow-sm transition-all hover:bg-teal-800 focus:outline-none focus-visible:ring-2 focus-visible:ring-teal-700 focus-visible:ring-offset-2"
            >
              <span>Partner With Us</span>
              <ArrowRight className="h-4 w-4" aria-hidden="true" />
            </button>
          </div>

          {/* Mobile Menu Toggle */}
          <button
            type="button"
            onClick={() => setMobileMenuOpen((prev) => !prev)}
            aria-expanded={mobileMenuOpen}
            aria-label={mobileMenuOpen ? "Close navigation menu" : "Open navigation menu"}
            className="inline-flex items-center justify-center rounded-lg border border-slate-200 p-2 text-slate-700 hover:bg-slate-50 lg:hidden"
          >
            {mobileMenuOpen ? (
              <X className="h-5 w-5" aria-hidden="true" />
            ) : (
              <Menu className="h-5 w-5" aria-hidden="true" />
            )}
          </button>
        </nav>

        {/* Mobile Drawer */}
        {mobileMenuOpen && (
          <div className="border-t border-slate-200 bg-white px-4 py-4 shadow-lg lg:hidden">
            <div className="flex flex-col gap-2">
              {BRAND.navLinks.map((item) => (
                <button
                  key={item.label}
                  type="button"
                  onClick={() => handleNavClick(item.href, item.audienceTarget)}
                  className="rounded-lg px-3 py-2.5 text-left text-sm font-medium text-slate-700 hover:bg-slate-50 hover:text-teal-700"
                >
                  {item.label}
                </button>
              ))}
              <div className="mt-3 grid grid-cols-1 gap-2 border-t border-slate-200 pt-3 sm:grid-cols-2">
                <button
                  type="button"
                  onClick={() => handleCtaClick("patient")}
                  className="rounded-lg border border-slate-300 bg-white px-4 py-2.5 text-center text-sm font-semibold text-slate-800"
                >
                  Submit a Scan
                </button>
                <button
                  type="button"
                  onClick={() => handleCtaClick("enterprise")}
                  className="rounded-lg bg-teal-700 px-4 py-2.5 text-center text-sm font-semibold text-white"
                >
                  Partner With Us
                </button>
              </div>
            </div>
          </div>
        )}
      </header>
    </>
  );
}
