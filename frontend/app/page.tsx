"use client";

import { useEffect, useState } from "react";
import CapacityTable from "@/components/CapacityTable";
import Chart from "@/components/Chart";
import ControlPanel from "@/components/ControlPanel";
import MetricCard from "@/components/MetricCard";
import SplashScreen from "@/components/SplashScreen";
import UploadPanel from "@/components/UploadPanel";
import {
  CapacityResponse,
  ForecastResponse,
  HorizonOption,
  ModelOption,
  ResetResponse,
  ScenarioOption,
  UploadResponse,
  fetchCapacity,
  fetchForecast,
  fetchHealth,
  getApiBaseUrl,
  isAbortError,
} from "@/lib/api";

type HealthStatus = "checking" | "ok" | "error";

export default function DashboardPage() {
  const [horizon, setHorizon] = useState<HorizonOption>(14);
  const [model, setModel] = useState<ModelOption>("hgbr");
  const [scenario, setScenario] = useState<ScenarioOption>("base");

  const [forecastData, setForecastData] = useState<ForecastResponse | null>(
    null,
  );
  const [capacityData, setCapacityData] = useState<CapacityResponse | null>(
    null,
  );
  const [isLoading, setIsLoading] = useState<boolean>(true);
  const [isBooting, setIsBooting] = useState<boolean>(true);
  const [error, setError] = useState<string | null>(null);
  const [healthStatus, setHealthStatus] = useState<HealthStatus>("checking");
  const [retryCount, setRetryCount] = useState<number>(0);
  const [activeDataset, setActiveDataset] = useState<UploadResponse | null>(
    null,
  );

  useEffect(() => {
    const controller = new AbortController();
    setHealthStatus("checking");

    fetchHealth(controller.signal)
      .then(() => {
        if (!controller.signal.aborted) {
          setHealthStatus("ok");
        }
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted || isAbortError(err)) {
          return;
        }
        setHealthStatus("error");
      });

    return () => controller.abort();
  }, [retryCount]);

  useEffect(() => {
    const controller = new AbortController();
    setIsLoading(true);
    setError(null);

    Promise.all([
      fetchForecast({ horizon, model, scenario }, controller.signal),
      fetchCapacity({ horizon, scenario, model }, controller.signal),
    ])
      .then(([forecastResponse, capacityResponse]) => {
        if (controller.signal.aborted) {
          return;
        }
        setForecastData(forecastResponse);
        setCapacityData(capacityResponse);
        setIsLoading(false);
      })
      .catch((err: unknown) => {
        if (controller.signal.aborted || isAbortError(err)) {
          return;
        }
        const message =
          err instanceof Error
            ? err.message
            : "Failed to load forecast and capacity data.";
        setError(message);
        setIsLoading(false);
      })
      .finally(() => {
        if (!controller.signal.aborted) {
          setIsBooting(false);
        }
      });

    return () => controller.abort();
  }, [horizon, model, scenario, retryCount]);

  const handleRetry = () => {
    setRetryCount((prev) => prev + 1);
  };

  const handleUploadSuccess = (result: UploadResponse | null) => {
    if (result === null) {
      setActiveDataset(null);
      setModel("hgbr");
      setRetryCount((prev) => prev + 1);
      return;
    }
    setActiveDataset(result);
    setModel(result.selected_model);
    setRetryCount((prev) => prev + 1);
  };

  const handleResetSuccess = (result: ResetResponse) => {
    setActiveDataset(null);
    setModel(result.selected_model);
    setRetryCount((prev) => prev + 1);
  };

  const activeForecast = !error && !isLoading ? forecastData : null;
  const activeCapacity = !error && !isLoading ? capacityData : null;

  const statusLabel =
    healthStatus === "ok"
      ? "API connected"
      : healthStatus === "error"
        ? "API unreachable"
        : "Checking API";

  const statusDotClass =
    healthStatus === "ok"
      ? "bg-emerald-700"
      : healthStatus === "error"
        ? "bg-red-700"
        : "bg-text-secondary";

  if (isBooting) {
    return <SplashScreen />;
  }

  return (
    <div className="max-w-6xl mx-auto px-6 sm:px-8 py-8 sm:py-10 space-y-6">
      <div className="flex flex-col sm:flex-row sm:items-end justify-between gap-3">
        <div>
          <h1 className="text-[28px] sm:text-[36px] font-medium tracking-tight text-text-primary leading-[1.08]">
            Bike-share demand forecast and unit plan
          </h1>
          <p className="mt-2 text-[15px] sm:text-[16px] leading-[1.6] text-text-secondary tabular-nums">
            {activeDataset
              ? `Active dataset: ${activeDataset.filename} (${activeDataset.rows_loaded.toLocaleString("en-US")} rows, ${activeDataset.date_start} to ${activeDataset.date_end}) · 250 rentals per unit.`
              : "60-day history, 110-day holdout test metrics, and daily capacity at 250 rentals per unit."}
          </p>
        </div>

        <div
          aria-live="polite"
          className="inline-flex items-center gap-2 px-3 py-1.5 rounded-pill bg-surface border border-border shadow-card font-mono text-label-md uppercase tracking-wider text-text-secondary shrink-0"
        >
          <span
            aria-hidden="true"
            className={`inline-block w-2 h-2 rounded-full ${statusDotClass}`}
          />
          <span>{statusLabel}</span>
        </div>
      </div>

      <UploadPanel
        hasCustomDataset={activeDataset !== null}
        onUploadSuccess={handleUploadSuccess}
        onResetSuccess={handleResetSuccess}
      />

      <ControlPanel
        horizon={horizon}
        model={model}
        scenario={scenario}
        onHorizonChange={setHorizon}
        onModelChange={setModel}
        onScenarioChange={setScenario}
      />

      {error ? (
        <div
          role="alert"
          className="bg-surface border border-red-700/30 rounded-card shadow-card p-6 flex flex-col sm:flex-row sm:items-center justify-between gap-4"
        >
          <div>
            <p className="text-[15px] font-semibold text-text-primary">
              Unable to load forecast and capacity data
            </p>
            <p className="mt-1 text-[14px] text-text-secondary">{error}</p>
            <p className="mt-1 font-mono text-xs text-text-secondary tabular-nums">
              API endpoint: {getApiBaseUrl()}
            </p>
          </div>
          <button
            type="button"
            onClick={handleRetry}
            className="min-h-[44px] px-5 rounded-control bg-primary text-white text-[14px] font-medium hover:bg-primary-hover transition-colors shrink-0"
          >
            Retry request
          </button>
        </div>
      ) : null}

      <MetricCard
        metrics={activeForecast?.metrics ?? null}
        model={model}
        selectedModel={activeForecast?.selected_model ?? null}
        loading={isLoading}
      />

      <Chart
        historical={activeForecast?.historical ?? []}
        forecast={activeForecast?.forecast ?? []}
        horizon={horizon}
        model={model}
        scenario={scenario}
        loading={isLoading}
      />

      <CapacityTable
        rows={activeCapacity?.rows ?? []}
        summary={activeCapacity?.summary ?? null}
        horizon={horizon}
        scenario={scenario}
        loading={isLoading}
      />
    </div>
  );
}
