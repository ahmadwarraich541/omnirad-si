"use client";

import { useState, type FormEvent } from "react";
import { motion, AnimatePresence } from "framer-motion";
import {
  UserRound,
  Building2,
  CheckCircle2,
  ShieldCheck,
  Send,
  RotateCcw,
} from "lucide-react";
import { BRAND } from "@/config/brand";

interface ContactSectionProps {
  activeTab: "patient" | "enterprise";
  onChangeTab: (tab: "patient" | "enterprise") => void;
}

interface PatientFormState {
  fullName: string;
  contactEmailOrPhone: string;
  modality: string;
  studyDelivery: string;
  clinicalNotes: string;
  consentChecked: boolean;
}

interface EnterpriseFormState {
  contactName: string;
  organizationName: string;
  workEmail: string;
  monthlyVolume: string;
  pacsStack: string;
  deploymentPreference: string;
}

export function ContactSection({
  activeTab,
  onChangeTab,
}: ContactSectionProps) {
  const [patientForm, setPatientForm] = useState<PatientFormState>({
    fullName: "",
    contactEmailOrPhone: "",
    modality: "CT Scan (Triphasic / Contrast / Plain)",
    studyDelivery: "DICOM Portal Link / Google Drive",
    clinicalNotes: "",
    consentChecked: true,
  });

  const [enterpriseForm, setEnterpriseForm] = useState<EnterpriseFormState>({
    contactName: "",
    organizationName: "",
    workEmail: "",
    monthlyVolume: "500 – 2,500 scans / month",
    pacsStack: "DICOMweb / PACS C-STORE",
    deploymentPreference: "On-Premise (24 GB Clinical GPU)",
  });

  const [errors, setErrors] = useState<Record<string, string>>({});
  const [submittedRef, setSubmittedRef] = useState<string | null>(null);

  const handleTabSwitch = (tab: "patient" | "enterprise") => {
    setErrors({});
    setSubmittedRef(null);
    onChangeTab(tab);
  };

  const handlePatientSubmit = (e: FormEvent) => {
    e.preventDefault();
    const nextErrors: Record<string, string> = {};
    if (!patientForm.fullName.trim()) {
      nextErrors.fullName = "Please enter the patient or requester name.";
    }
    if (!patientForm.contactEmailOrPhone.trim()) {
      nextErrors.contactEmailOrPhone =
        "Please provide an email address or WhatsApp/phone number.";
    }
    if (!patientForm.consentChecked) {
      nextErrors.consentChecked =
        "Please confirm review under our clinical privacy protocol.";
    }

    if (Object.keys(nextErrors).length > 0) {
      setErrors(nextErrors);
      return;
    }

    setErrors({});
    setSubmittedRef(`OMR-PAT-${Math.floor(1000 + Math.random() * 9000)}`);
  };

  const handleEnterpriseSubmit = (e: FormEvent) => {
    e.preventDefault();
    const nextErrors: Record<string, string> = {};
    if (!enterpriseForm.contactName.trim()) {
      nextErrors.contactName = "Please enter your name and clinical or IT role.";
    }
    if (!enterpriseForm.organizationName.trim()) {
      nextErrors.organizationName =
        "Please enter your hospital or diagnostic center name.";
    }
    if (
      !enterpriseForm.workEmail.trim() ||
      !enterpriseForm.workEmail.includes("@")
    ) {
      nextErrors.workEmail = "Please enter a valid work email address.";
    }

    if (Object.keys(nextErrors).length > 0) {
      setErrors(nextErrors);
      return;
    }

    setErrors({});
    setSubmittedRef(`OMR-ENT-${Math.floor(1000 + Math.random() * 9000)}`);
  };

  return (
    <section
      id="contact"
      className="border-b border-slate-200 bg-slate-50/70 py-16 sm:py-20"
    >
      <div className="mx-auto max-w-5xl px-4 sm:px-6 lg:px-8">
        <div className="text-center">
          <div className="font-mono text-xs font-semibold uppercase tracking-widest text-teal-700">
            Clinical Onboarding &amp; Pilots
          </div>
          <h2 className="mt-2.5 text-2xl font-bold tracking-tight text-slate-900 sm:text-4xl">
            Request a Verified Scan Review or Enterprise Pilot
          </h2>
          <p className="mx-auto mt-3 max-w-2xl text-base text-slate-600">
            Select your workflow below. Patient inquiries receive secure DICOM
            upload instructions; hospital and lab teams receive a live PACS
            integration walkthrough.
          </p>
        </div>

        <div className="mt-8 overflow-hidden rounded-2xl border border-slate-200 bg-white shadow-sm">
          {/* Engagement Tabs */}
          <div
            role="tablist"
            aria-label="Engagement inquiry type"
            className="grid grid-cols-1 border-b border-slate-200 bg-slate-50 sm:grid-cols-2"
          >
            <button
              role="tab"
              type="button"
              aria-selected={activeTab === "patient"}
              onClick={() => handleTabSwitch("patient")}
              className={`flex items-center justify-center gap-2.5 border-b-2 px-5 py-4 text-sm font-semibold transition-colors ${
                activeTab === "patient"
                  ? "border-teal-700 bg-white text-teal-800"
                  : "border-transparent text-slate-600 hover:text-slate-900"
              }`}
            >
              <UserRound className="h-4 w-4" aria-hidden="true" />
              <span>Patient Scan Inquiry</span>
            </button>
            <button
              role="tab"
              type="button"
              aria-selected={activeTab === "enterprise"}
              onClick={() => handleTabSwitch("enterprise")}
              className={`flex items-center justify-center gap-2.5 border-b-2 px-5 py-4 text-sm font-semibold transition-colors ${
                activeTab === "enterprise"
                  ? "border-teal-700 bg-white text-teal-800"
                  : "border-transparent text-slate-600 hover:text-slate-900"
              }`}
            >
              <Building2 className="h-4 w-4" aria-hidden="true" />
              <span>Hospital &amp; Lab Enterprise Pilot</span>
            </button>
          </div>

          <div className="p-6 sm:p-8">
            <AnimatePresence mode="wait">
              {submittedRef ? (
                <motion.div
                  key="confirmed"
                  initial={{ opacity: 0, scale: 0.98 }}
                  animate={{ opacity: 1, scale: 1 }}
                  exit={{ opacity: 0 }}
                  className="rounded-xl border border-teal-200 bg-teal-50/50 p-6 text-center sm:p-8"
                >
                  <div className="mx-auto flex h-12 w-12 items-center justify-center rounded-full bg-teal-700 text-white">
                    <CheckCircle2 className="h-6 w-6" aria-hidden="true" />
                  </div>
                  <div className="mt-4 font-mono text-xs font-semibold uppercase tracking-wider text-teal-800">
                    Reference ID: {submittedRef}
                  </div>
                  <h3 className="mt-1.5 text-xl font-bold text-slate-900">
                    {activeTab === "patient"
                      ? "Patient Scan Inquiry Logged"
                      : "Enterprise Pilot Request Received"}
                  </h3>
                  <p className="mx-auto mt-2 max-w-lg text-sm leading-relaxed text-slate-700">
                    {activeTab === "patient"
                      ? `Our clinical intake coordinator will send encrypted DICOM upload credentials to ${patientForm.contactEmailOrPhone}. Every report is audited and co-signed by a PMDC-licensed Consultant Radiologist.`
                      : `Our clinical solutions engineering team will reach out to ${enterpriseForm.workEmail} to schedule a PACS/DICOMweb pilot and 24 GB clinical GPU architecture review for ${enterpriseForm.organizationName}.`}
                  </p>
                  <button
                    type="button"
                    onClick={() => setSubmittedRef(null)}
                    className="mt-6 inline-flex items-center gap-2 rounded-lg border border-slate-300 bg-white px-4 py-2 text-xs font-semibold text-slate-800 hover:border-teal-700 hover:text-teal-800"
                  >
                    <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                    Submit Another Request
                  </button>
                </motion.div>
              ) : activeTab === "patient" ? (
                <motion.form
                  key="patient-form"
                  initial={{ opacity: 0, y: 6 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -6 }}
                  transition={{ duration: 0.2 }}
                  onSubmit={handlePatientSubmit}
                  noValidate
                  className="space-y-5"
                >
                  <div className="grid grid-cols-1 gap-5 sm:grid-cols-2">
                    <div>
                      <label
                        htmlFor="patient-name"
                        className="block text-xs font-semibold uppercase tracking-wider text-slate-700"
                      >
                        Patient or Family Requester Name *
                      </label>
                      <input
                        id="patient-name"
                        type="text"
                        value={patientForm.fullName}
                        onChange={(e) =>
                          setPatientForm((prev) => ({
                            ...prev,
                            fullName: e.target.value,
                          }))
                        }
                        aria-invalid={Boolean(errors.fullName)}
                        aria-describedby={
                          errors.fullName ? "patient-name-err" : undefined
                        }
                        placeholder="e.g., Ayesha Siddiqui"
                        className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3.5 py-2.5 text-sm text-slate-900 focus:border-teal-700 focus:outline-none focus:ring-2 focus:ring-teal-700/20"
                      />
                      {errors.fullName && (
                        <p
                          id="patient-name-err"
                          className="mt-1 text-xs font-medium text-red-600"
                        >
                          {errors.fullName}
                        </p>
                      )}
                    </div>

                    <div>
                      <label
                        htmlFor="patient-contact"
                        className="block text-xs font-semibold uppercase tracking-wider text-slate-700"
                      >
                        Email or Phone / WhatsApp *
                      </label>
                      <input
                        id="patient-contact"
                        type="text"
                        value={patientForm.contactEmailOrPhone}
                        onChange={(e) =>
                          setPatientForm((prev) => ({
                            ...prev,
                            contactEmailOrPhone: e.target.value,
                          }))
                        }
                        aria-invalid={Boolean(errors.contactEmailOrPhone)}
                        aria-describedby={
                          errors.contactEmailOrPhone
                            ? "patient-contact-err"
                            : undefined
                        }
                        placeholder="e.g., name@domain.com or +92 300 ..."
                        className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3.5 py-2.5 text-sm text-slate-900 focus:border-teal-700 focus:outline-none focus:ring-2 focus:ring-teal-700/20"
                      />
                      {errors.contactEmailOrPhone && (
                        <p
                          id="patient-contact-err"
                          className="mt-1 text-xs font-medium text-red-600"
                        >
                          {errors.contactEmailOrPhone}
                        </p>
                      )}
                    </div>
                  </div>

                  <div className="grid grid-cols-1 gap-5 sm:grid-cols-2">
                    <div>
                      <label
                        htmlFor="patient-modality"
                        className="block text-xs font-semibold uppercase tracking-wider text-slate-700"
                      >
                        Scan Modality
                      </label>
                      <select
                        id="patient-modality"
                        value={patientForm.modality}
                        onChange={(e) =>
                          setPatientForm((prev) => ({
                            ...prev,
                            modality: e.target.value,
                          }))
                        }
                        className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3.5 py-2.5 text-sm text-slate-900 focus:border-teal-700 focus:outline-none focus:ring-2 focus:ring-teal-700/20"
                      >
                        <option>CT Scan (Triphasic / Contrast / Plain)</option>
                        <option>MRI (Neuro / Abdomen / MSK / Pelvic)</option>
                        <option>PET/CT (18F-FDG / PSMA Oncology)</option>
                      </select>
                    </div>

                    <div>
                      <label
                        htmlFor="patient-delivery"
                        className="block text-xs font-semibold uppercase tracking-wider text-slate-700"
                      >
                        How You Have Your Scan
                      </label>
                      <select
                        id="patient-delivery"
                        value={patientForm.studyDelivery}
                        onChange={(e) =>
                          setPatientForm((prev) => ({
                            ...prev,
                            studyDelivery: e.target.value,
                          }))
                        }
                        className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3.5 py-2.5 text-sm text-slate-900 focus:border-teal-700 focus:outline-none focus:ring-2 focus:ring-teal-700/20"
                      >
                        <option>DICOM Portal Link / Google Drive</option>
                        <option>Hospital CD / DVD / USB DICOM Folder</option>
                        <option>Need Assistance Retrieving DICOM</option>
                      </select>
                    </div>
                  </div>

                  <div>
                    <label
                      htmlFor="patient-notes"
                      className="block text-xs font-semibold uppercase tracking-wider text-slate-700"
                    >
                      Clinical Question or Symptoms (Optional)
                    </label>
                    <textarea
                      id="patient-notes"
                      rows={3}
                      value={patientForm.clinicalNotes}
                      onChange={(e) =>
                        setPatientForm((prev) => ({
                          ...prev,
                          clinicalNotes: e.target.value,
                        }))
                      }
                      placeholder="Briefly describe your referring physician's question or second-opinion focus..."
                      className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3.5 py-2.5 text-sm text-slate-900 focus:border-teal-700 focus:outline-none focus:ring-2 focus:ring-teal-700/20"
                    />
                  </div>

                  <div className="flex items-start gap-2.5">
                    <input
                      id="patient-consent"
                      type="checkbox"
                      checked={patientForm.consentChecked}
                      onChange={(e) =>
                        setPatientForm((prev) => ({
                          ...prev,
                          consentChecked: e.target.checked,
                        }))
                      }
                      className="mt-1 h-4 w-4 rounded border-slate-300 text-teal-700 focus:ring-teal-700"
                    />
                    <label
                      htmlFor="patient-consent"
                      className="text-xs leading-relaxed text-slate-600"
                    >
                      I understand that my study will be processed by{" "}
                      {BRAND.brandName} under encrypted privacy controls and
                      mandatorily verified by a PMDC-licensed Consultant
                      Radiologist.
                    </label>
                  </div>
                  {errors.consentChecked && (
                    <p className="text-xs font-medium text-red-600">
                      {errors.consentChecked}
                    </p>
                  )}

                  <div className="flex flex-col items-start justify-between gap-3 border-t border-slate-200 pt-4 sm:flex-row sm:items-center">
                    <span className="inline-flex items-center gap-1.5 font-mono text-[11px] text-slate-500">
                      <ShieldCheck className="h-4 w-4 text-teal-700" aria-hidden="true" />
                      {BRAND.clinicalEmail} • Encrypted Intake
                    </span>
                    <button
                      type="submit"
                      className="inline-flex items-center gap-2 rounded-xl bg-teal-700 px-6 py-3 text-sm font-semibold text-white shadow-sm transition-colors hover:bg-teal-800"
                    >
                      <Send className="h-4 w-4" aria-hidden="true" />
                      <span>Request Verified Scan Review</span>
                    </button>
                  </div>
                </motion.form>
              ) : (
                <motion.form
                  key="enterprise-form"
                  initial={{ opacity: 0, y: 6 }}
                  animate={{ opacity: 1, y: 0 }}
                  exit={{ opacity: 0, y: -6 }}
                  transition={{ duration: 0.2 }}
                  onSubmit={handleEnterpriseSubmit}
                  noValidate
                  className="space-y-5"
                >
                  <div className="grid grid-cols-1 gap-5 sm:grid-cols-2">
                    <div>
                      <label
                        htmlFor="ent-name"
                        className="block text-xs font-semibold uppercase tracking-wider text-slate-700"
                      >
                        Director / Lead Clinician Name *
                      </label>
                      <input
                        id="ent-name"
                        type="text"
                        value={enterpriseForm.contactName}
                        onChange={(e) =>
                          setEnterpriseForm((prev) => ({
                            ...prev,
                            contactName: e.target.value,
                          }))
                        }
                        aria-invalid={Boolean(errors.contactName)}
                        aria-describedby={
                          errors.contactName ? "ent-name-err" : undefined
                        }
                        placeholder="e.g., Dr. Salman Qureshi, Chief of Radiology"
                        className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3.5 py-2.5 text-sm text-slate-900 focus:border-teal-700 focus:outline-none focus:ring-2 focus:ring-teal-700/20"
                      />
                      {errors.contactName && (
                        <p
                          id="ent-name-err"
                          className="mt-1 text-xs font-medium text-red-600"
                        >
                          {errors.contactName}
                        </p>
                      )}
                    </div>

                    <div>
                      <label
                        htmlFor="ent-org"
                        className="block text-xs font-semibold uppercase tracking-wider text-slate-700"
                      >
                        Hospital / Diagnostic Lab Name *
                      </label>
                      <input
                        id="ent-org"
                        type="text"
                        value={enterpriseForm.organizationName}
                        onChange={(e) =>
                          setEnterpriseForm((prev) => ({
                            ...prev,
                            organizationName: e.target.value,
                          }))
                        }
                        aria-invalid={Boolean(errors.organizationName)}
                        aria-describedby={
                          errors.organizationName ? "ent-org-err" : undefined
                        }
                        placeholder="e.g., Crescent Diagnostic Imaging Center"
                        className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3.5 py-2.5 text-sm text-slate-900 focus:border-teal-700 focus:outline-none focus:ring-2 focus:ring-teal-700/20"
                      />
                      {errors.organizationName && (
                        <p
                          id="ent-org-err"
                          className="mt-1 text-xs font-medium text-red-600"
                        >
                          {errors.organizationName}
                        </p>
                      )}
                    </div>
                  </div>

                  <div className="grid grid-cols-1 gap-5 sm:grid-cols-3">
                    <div>
                      <label
                        htmlFor="ent-email"
                        className="block text-xs font-semibold uppercase tracking-wider text-slate-700"
                      >
                        Institutional Email *
                      </label>
                      <input
                        id="ent-email"
                        type="email"
                        value={enterpriseForm.workEmail}
                        onChange={(e) =>
                          setEnterpriseForm((prev) => ({
                            ...prev,
                            workEmail: e.target.value,
                          }))
                        }
                        aria-invalid={Boolean(errors.workEmail)}
                        aria-describedby={
                          errors.workEmail ? "ent-email-err" : undefined
                        }
                        placeholder="radiology@hospital.org"
                        className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3.5 py-2.5 text-sm text-slate-900 focus:border-teal-700 focus:outline-none focus:ring-2 focus:ring-teal-700/20"
                      />
                      {errors.workEmail && (
                        <p
                          id="ent-email-err"
                          className="mt-1 text-xs font-medium text-red-600"
                        >
                          {errors.workEmail}
                        </p>
                      )}
                    </div>

                    <div>
                      <label
                        htmlFor="ent-vol"
                        className="block text-xs font-semibold uppercase tracking-wider text-slate-700"
                      >
                        Monthly Study Volume
                      </label>
                      <select
                        id="ent-vol"
                        value={enterpriseForm.monthlyVolume}
                        onChange={(e) =>
                          setEnterpriseForm((prev) => ({
                            ...prev,
                            monthlyVolume: e.target.value,
                          }))
                        }
                        className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3.5 py-2.5 text-sm text-slate-900 focus:border-teal-700 focus:outline-none focus:ring-2 focus:ring-teal-700/20"
                      >
                        <option>Under 500 scans / month</option>
                        <option>500 – 2,500 scans / month</option>
                        <option>2,500 – 10,000+ scans / month</option>
                      </select>
                    </div>

                    <div>
                      <label
                        htmlFor="ent-deploy"
                        className="block text-xs font-semibold uppercase tracking-wider text-slate-700"
                      >
                        Deployment Mode
                      </label>
                      <select
                        id="ent-deploy"
                        value={enterpriseForm.deploymentPreference}
                        onChange={(e) =>
                          setEnterpriseForm((prev) => ({
                            ...prev,
                            deploymentPreference: e.target.value,
                          }))
                        }
                        className="mt-1.5 w-full rounded-lg border border-slate-300 bg-white px-3.5 py-2.5 text-sm text-slate-900 focus:border-teal-700 focus:outline-none focus:ring-2 focus:ring-teal-700/20"
                      >
                        <option>On-Premise (24 GB Clinical GPU)</option>
                        <option>Hybrid PACS + 24/7 Consultant Pool</option>
                        <option>DICOMweb Cloud Pilot</option>
                      </select>
                    </div>
                  </div>

                  <div className="flex flex-col items-start justify-between gap-3 border-t border-slate-200 pt-4 sm:flex-row sm:items-center">
                    <span className="inline-flex items-center gap-1.5 font-mono text-[11px] text-slate-500">
                      <ShieldCheck className="h-4 w-4 text-teal-700" aria-hidden="true" />
                      {BRAND.enterpriseEmail} • PACS / HL7 Sandbox Included
                    </span>
                    <button
                      type="submit"
                      className="inline-flex items-center gap-2 rounded-xl bg-teal-700 px-6 py-3 text-sm font-semibold text-white shadow-sm transition-colors hover:bg-teal-800"
                    >
                      <Send className="h-4 w-4" aria-hidden="true" />
                      <span>Schedule Live Pilot &amp; PACS Demo</span>
                    </button>
                  </div>
                </motion.form>
              )}
            </AnimatePresence>
          </div>
        </div>
      </div>
    </section>
  );
}
