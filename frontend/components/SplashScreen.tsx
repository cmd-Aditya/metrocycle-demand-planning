import Logo from "@/components/Logo";

export default function SplashScreen() {
  return (
    <div
      role="status"
      aria-live="polite"
      className="fixed inset-0 z-50 flex flex-col items-center justify-center bg-background px-6"
    >
      <div className="flex flex-col items-center">
        <div className="flex items-center gap-3.5 sm:gap-4">
          <Logo className="w-14 h-14 sm:w-16 sm:h-16 shrink-0 pf-logo-pulse" />
          <div className="overflow-hidden">
            <span className="block text-[28px] sm:text-[32px] font-semibold tracking-tight leading-[1.15] text-text-primary pf-masked-reveal">
              MetroCycle
            </span>
          </div>
        </div>

        <div
          aria-hidden="true"
          className="mt-6 w-48 sm:w-56 h-[2px] rounded-pill bg-border overflow-hidden"
        >
          <div className="h-full w-full rounded-pill bg-primary pf-track-pulse" />
        </div>

        <div className="mt-3 overflow-hidden">
          <p className="text-center font-mono text-label-md uppercase tracking-wider text-text-secondary pf-masked-reveal-delayed">
            Initializing forecast engine...
          </p>
        </div>
      </div>
    </div>
  );
}
