"use client";

import { useState } from "react";
import { Navbar } from "./Navbar";
import { HeroSection } from "./HeroSection";
import { ModalitiesSection } from "./ModalitiesSection";
import { AudienceSwitcherSection } from "./AudienceSwitcherSection";
import { ArchitectureSection } from "./ArchitectureSection";
import { SampleReportSection } from "./SampleReportSection";
import { GovernanceSection } from "./GovernanceSection";
import { ContactSection } from "./ContactSection";
import { Footer } from "./Footer";

export function OmniRadPageClient() {
  const [activeAudience, setActiveAudience] = useState<"patients" | "hospitals">(
    "patients"
  );
  const [activeContactTab, setActiveContactTab] = useState<
    "patient" | "enterprise"
  >("patient");

  const scrollToContact = (tab: "patient" | "enterprise") => {
    setActiveContactTab(tab);
    const el = document.querySelector("#contact");
    if (el) {
      el.scrollIntoView({ behavior: "smooth" });
    }
  };

  return (
    <div className="min-h-screen bg-white text-slate-900">
      <Navbar
        onSelectAudience={setActiveAudience}
        onSelectContact={setActiveContactTab}
      />

      <main>
        <HeroSection
          onPatientCta={() => scrollToContact("patient")}
          onEnterpriseCta={() => scrollToContact("enterprise")}
        />

        <ModalitiesSection />

        <AudienceSwitcherSection
          activeAudience={activeAudience}
          onChangeAudience={setActiveAudience}
          onStartPatientInquiry={() => scrollToContact("patient")}
          onStartEnterpriseInquiry={() => scrollToContact("enterprise")}
        />

        <ArchitectureSection />

        <SampleReportSection />

        <GovernanceSection />

        <ContactSection
          activeTab={activeContactTab}
          onChangeTab={setActiveContactTab}
        />
      </main>

      <Footer />
    </div>
  );
}
