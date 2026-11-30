import type { Metadata, Viewport } from "next";
import { Inter } from "next/font/google";
import type { ReactNode } from "react";
import "./globals.css";

const inter = Inter({
  subsets: ["latin"],
  variable: "--font-inter",
  display: "swap",
});

export const metadata: Metadata = {
  title: "MetroCycle — Bike-Share Demand & Capacity Plan",
  description:
    "Daily bike-share demand forecasting, holdout validation metrics, and scenario capacity sizing.",
  other: {
    "page-type": "software",
    "site-kind": "software",
  },
};

export const viewport: Viewport = {
  width: "device-width",
  initialScale: 1,
  themeColor: "#f6f6f4",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: ReactNode;
}>) {
  return (
    <html lang="en" data-type="software" className={inter.variable}>
      <body className="min-h-screen flex flex-col bg-ground text-ink font-sans antialiased">
        <a href="#main-content" className="skip-link">
          Skip to content
        </a>

        <header className="border-b border-black/10 bg-surface">
          <div className="max-w-6xl mx-auto px-6 sm:px-8 h-16 flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2.5">
              <svg
                width="20"
                height="20"
                viewBox="0 0 20 20"
                fill="none"
                aria-hidden="true"
                className="shrink-0"
              >
                <circle
                  cx="10"
                  cy="10"
                  r="8"
                  stroke="#141416"
                  strokeWidth="1.75"
                />
                <circle cx="10" cy="10" r="3" fill="#1d4ed8" />
              </svg>
              <span className="text-[17px] font-semibold tracking-tight text-ink">
                MetroCycle
              </span>
            </div>
            <p className="text-[14px] text-muted">
              Daily demand forecasting &amp; fleet capacity
            </p>
          </div>
        </header>

        <main id="main-content" className="flex-1">
          {children}
        </main>

        <footer className="border-t border-black/10 bg-ground">
          <div className="max-w-6xl mx-auto px-6 sm:px-8 py-5 flex flex-wrap items-center justify-between gap-2 text-[13px] text-muted tabular-nums">
            <span>MetroCycle Operations</span>
            <span>
              60-day history · 110-day holdout test · 250 rentals/unit sizing rule
            </span>
          </div>
        </footer>
      </body>
    </html>
  );
}
