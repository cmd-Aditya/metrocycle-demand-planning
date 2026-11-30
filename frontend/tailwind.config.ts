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
        sans: ["var(--font-inter)", "ui-sans-serif", "system-ui", "sans-serif"],
      },
      colors: {
        ground: "#f6f6f4",
        surface: "#ffffff",
        ink: "#141416",
        muted: "#52525b",
        accent: {
          DEFAULT: "#1d4ed8",
          hover: "#1e40af",
        },
        hairline: "rgba(20, 20, 22, 0.1)",
      },
    },
  },
  plugins: [],
};

export default config;
