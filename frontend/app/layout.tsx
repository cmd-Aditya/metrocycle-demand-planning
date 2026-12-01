import type { Metadata, Viewport } from "next";
import { Inter, JetBrains_Mono } from "next/font/google";
import type { ReactNode } from "react";
import Logo from "@/components/Logo";
import "./globals.css";

const inter = Inter({
  subsets: ["latin"],
  variable: "--font-inter",
  display: "swap",
});

const jetbrainsMono = JetBrains_Mono({
  subsets: ["latin"],
  variable: "--font-jetbrains-mono",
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
  themeColor: "#FDFBF7",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: ReactNode;
}>) {
  return (
    <html
      lang="en"
      data-type="software"
      className={`${inter.variable} ${jetbrainsMono.variable}`}
    >
      <body className="min-h-screen flex flex-col bg-background text-text-primary font-sans antialiased">
        <a href="#main-content" className="skip-link">
          Skip to content
        </a>

        <header className="border-b border-border bg-surface">
          <div className="max-w-6xl mx-auto px-6 sm:px-8 h-16 flex flex-wrap items-center justify-between gap-3">
            <div className="flex items-center gap-2.5">
              <Logo className="w-7 h-7 shrink-0" />
              <span className="text-[17px] font-semibold tracking-tight text-text-primary">
                MetroCycle
              </span>
            </div>
            <p className="font-mono text-xs uppercase tracking-wider text-text-secondary">
              Daily demand forecasting &amp; fleet capacity
            </p>
          </div>
        </header>

        <main id="main-content" className="flex-1">
          {children}
        </main>

        <footer className="border-t border-border bg-background">
          <div className="max-w-6xl mx-auto px-6 sm:px-8 py-5 flex flex-wrap items-center justify-between gap-2 font-mono text-xs text-text-secondary tabular-nums">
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
