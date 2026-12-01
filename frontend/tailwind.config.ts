import type { Config } from "tailwindcss";

const config: Config = {
  content: [
    "./app/**/*.{js,ts,jsx,tsx,mdx}",
    "./components/**/*.{js,ts,jsx,tsx,mdx}",
    "./lib/**/*.{js,ts,jsx,tsx,mdx}",
  ],
  theme: {
    extend: {
      fontFamily: {
        sans: ["var(--font-inter)", "system-ui", "-apple-system", "sans-serif"],
        mono: [
          "var(--font-jetbrains-mono)",
          "ui-monospace",
          "SFMono-Regular",
          "monospace",
        ],
      },
      colors: {
        primary: "#E65C00",
        "primary-hover": "#CC5200",
        secondary: "#FDFBF7",
        background: "#FDFBF7",
        surface: "#F7F4EB",
        "text-primary": "#111827",
        "text-secondary": "#4B5563",
        border: "#E5E7EB",
        accent: "#FFB380",
      },
      fontSize: {
        "display-lg": [
          "64px",
          { lineHeight: "1.04", letterSpacing: "0", fontWeight: "500" },
        ],
        "body-md": ["16px", { lineHeight: "1.6", fontWeight: "400" }],
        "label-md": ["12px", { lineHeight: "1.2", fontWeight: "600" }],
      },
      borderRadius: {
        card: "16px",
        control: "8px",
        pill: "9999px",
      },
      boxShadow: {
        card: "0 1px 2px rgba(17, 24, 39, 0.04), 0 4px 12px rgba(17, 24, 39, 0.03)",
      },
    },
  },
  plugins: [],
};

export default config;
