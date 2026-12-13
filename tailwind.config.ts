import type { Config } from "tailwindcss";

const config: Config = {
  content: ["./src/**/*.{ts,tsx}"],
  theme: {
    extend: {
      fontFamily: {
        sans: ["var(--font-jakarta)", "system-ui", "sans-serif"],
        mono: ["var(--font-jetbrains)", "ui-monospace", "monospace"],
      },
      colors: {
        "clinical-teal": "#0F766E",
        "clinical-cyan": "#0284C7",
        "clinical-slate": "#0F172A",
        "clinical-surface": "#F8FAFC",
        "clinical-border": "#E2E8F0",
      },
    },
  },
  plugins: [],
};

export default config;
