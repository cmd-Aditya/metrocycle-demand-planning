"use client";

import {
  HorizonOption,
  MODEL_LABELS,
  ModelOption,
  SCENARIO_LABELS,
  ScenarioOption,
} from "@/lib/api";

const HORIZON_OPTIONS: readonly HorizonOption[] = [7, 14, 30];

const MODEL_OPTIONS: readonly ModelOption[] = [
  "seasonal_naive",
  "moving_average_7",
  "ridge",
  "hgbr",
];

const SCENARIO_OPTIONS: readonly ScenarioOption[] = [
  "lower",
  "base",
  "higher",
];

export interface ControlPanelProps {
  horizon: HorizonOption;
  model: ModelOption;
  scenario: ScenarioOption;
  disabled?: boolean;
  onHorizonChange: (horizon: HorizonOption) => void;
  onModelChange: (model: ModelOption) => void;
  onScenarioChange: (scenario: ScenarioOption) => void;
}

export default function ControlPanel({
  horizon,
  model,
  scenario,
  disabled = false,
  onHorizonChange,
  onModelChange,
  onScenarioChange,
}: ControlPanelProps) {
  return (
    <section
      aria-label="Forecast and capacity controls"
      className="bg-surface border border-border rounded-card shadow-card p-6"
    >
      <div className="grid grid-cols-1 lg:grid-cols-12 gap-5 items-end">
        <div className="lg:col-span-3">
          <span
            id="horizon-control-label"
            className="block font-mono text-xs font-semibold uppercase tracking-wider text-text-secondary mb-2"
          >
            Horizon
          </span>
          <div
            role="group"
            aria-labelledby="horizon-control-label"
            className="grid grid-cols-3 gap-2"
          >
            {HORIZON_OPTIONS.map((option) => {
              const isActive = horizon === option;
              return (
                <button
                  key={option}
                  type="button"
                  disabled={disabled}
                  aria-pressed={isActive}
                  onClick={() => onHorizonChange(option)}
                  className={`min-h-[44px] px-2.5 rounded-control border text-[14px] font-medium tabular-nums whitespace-nowrap transition-colors ${
                    isActive
                      ? "bg-primary text-white border-primary hover:bg-primary-hover"
                      : "bg-background text-text-primary border-border hover:bg-accent/20 hover:border-primary/40"
                  } disabled:opacity-50 disabled:cursor-not-allowed`}
                >
                  {option} days
                </button>
              );
            })}
          </div>
        </div>

        <div className="lg:col-span-4">
          <label
            htmlFor="model-select"
            className="block font-mono text-xs font-semibold uppercase tracking-wider text-text-secondary mb-2"
          >
            Model
          </label>
          <div className="relative">
            <select
              id="model-select"
              value={model}
              disabled={disabled}
              onChange={(event) =>
                onModelChange(event.target.value as ModelOption)
              }
              className="w-full min-h-[44px] pl-3.5 pr-10 rounded-control border border-border bg-background text-[16px] sm:text-[15px] font-medium text-text-primary appearance-none cursor-pointer hover:bg-accent/10 hover:border-primary/40 transition-colors disabled:opacity-50 disabled:cursor-not-allowed"
            >
              {MODEL_OPTIONS.map((option) => (
                <option key={option} value={option}>
                  {MODEL_LABELS[option]}
                </option>
              ))}
            </select>
            <svg
              width="16"
              height="16"
              viewBox="0 0 16 16"
              fill="none"
              aria-hidden="true"
              className="pointer-events-none absolute right-3 top-1/2 -translate-y-1/2 text-text-secondary"
            >
              <path
                d="M4 6L8 10L12 6"
                stroke="currentColor"
                strokeWidth="1.5"
                strokeLinecap="round"
                strokeLinejoin="round"
              />
            </svg>
          </div>
        </div>

        <div className="lg:col-span-5">
          <span
            id="scenario-control-label"
            className="block font-mono text-xs font-semibold uppercase tracking-wider text-text-secondary mb-2"
          >
            Scenario
          </span>
          <div
            role="group"
            aria-labelledby="scenario-control-label"
            className="grid grid-cols-1 sm:grid-cols-3 gap-2"
          >
            {SCENARIO_OPTIONS.map((option) => {
              const isActive = scenario === option;
              return (
                <button
                  key={option}
                  type="button"
                  disabled={disabled}
                  aria-pressed={isActive}
                  onClick={() => onScenarioChange(option)}
                  className={`min-h-[44px] px-3 rounded-control border text-[14px] font-medium tabular-nums whitespace-nowrap transition-colors ${
                    isActive
                      ? "bg-primary text-white border-primary hover:bg-primary-hover"
                      : "bg-background text-text-primary border-border hover:bg-accent/20 hover:border-primary/40"
                  } disabled:opacity-50 disabled:cursor-not-allowed`}
                >
                  {SCENARIO_LABELS[option]}
                </button>
              );
            })}
          </div>
        </div>
      </div>
    </section>
  );
}
