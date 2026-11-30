"use client";

import { useMemo } from "react";
import {
  CartesianGrid,
  Line,
  LineChart,
  ReferenceLine,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from "recharts";
import {
  HorizonOption,
  MODEL_LABELS,
  ModelOption,
  SCENARIO_LABELS,
  ScenarioOption,
  TimeSeriesPoint,
  parseIsoDateParts,
} from "@/lib/api";

export interface ChartProps {
  historical: TimeSeriesPoint[];
  forecast: TimeSeriesPoint[];
  horizon: HorizonOption;
  model: ModelOption;
  scenario: ScenarioOption;
  loading: boolean;
}

interface ChartDatum {
  date: string;
  historical: number | null;
  forecast: number | null;
  isBridge: boolean;
}

interface TooltipPayloadEntry {
  payload?: ChartDatum;
}

interface CustomTooltipProps {
  active?: boolean;
  payload?: ReadonlyArray<TooltipPayloadEntry>;
  label?: string | number;
  scenario: ScenarioOption;
}

const SCENARIO_TITLES: Record<ScenarioOption, string> = {
  lower: "Lower",
  base: "Base",
  higher: "Higher",
};

const MONTH_NAMES = [
  "Jan",
  "Feb",
  "Mar",
  "Apr",
  "May",
  "Jun",
  "Jul",
  "Aug",
  "Sep",
  "Oct",
  "Nov",
  "Dec",
] as const;

function formatAxisDate(isoDate: string): string {
  const parsed = parseIsoDateParts(isoDate);
  if (!parsed) {
    return isoDate;
  }
  return `${MONTH_NAMES[parsed.monthIndex]} ${parsed.day}`;
}

function formatTooltipDate(isoDate: string): string {
  const parsed = parseIsoDateParts(isoDate);
  if (!parsed) {
    return isoDate;
  }
  return `${MONTH_NAMES[parsed.monthIndex]} ${parsed.day}, ${parsed.year}`;
}

function CustomTooltip({ active, payload, label, scenario }: CustomTooltipProps) {
  if (!active || !payload || payload.length === 0) {
    return null;
  }

  const datum = payload[0]?.payload;
  if (!datum) {
    return null;
  }

  const historicalValue = datum.historical;
  const forecastValue = datum.isBridge ? null : datum.forecast;

  if (historicalValue === null && forecastValue === null) {
    return null;
  }

  const dateText = datum.date
    ? formatTooltipDate(datum.date)
    : String(label ?? "");

  return (
    <div className="bg-surface border border-black/10 rounded-md px-3.5 py-2.5 text-[13px]">
      <p className="font-medium text-ink tabular-nums mb-1.5">{dateText}</p>
      <div className="space-y-1">
        {historicalValue !== null ? (
          <div className="flex items-center justify-between gap-4">
            <span className="flex items-center gap-2 text-muted">
              <span
                aria-hidden="true"
                className="inline-block w-2.5 h-0.5 bg-muted"
              />
              Historical
            </span>
            <span className="font-medium text-ink tabular-nums">
              {Math.round(historicalValue).toLocaleString("en-US")} rentals
            </span>
          </div>
        ) : null}
        {forecastValue !== null ? (
          <div className="flex items-center justify-between gap-4">
            <span className="flex items-center gap-2 text-muted">
              <span
                aria-hidden="true"
                className="inline-block w-2.5 h-0.5 bg-accent"
              />
              Forecast · {SCENARIO_LABELS[scenario]}
            </span>
            <span className="font-medium text-ink tabular-nums">
              {Math.round(forecastValue).toLocaleString("en-US")} rentals
            </span>
          </div>
        ) : null}
      </div>
    </div>
  );
}

export default function Chart({
  historical,
  forecast,
  horizon,
  model,
  scenario,
  loading,
}: ChartProps) {
  const { chartData, firstForecastDate, yDomain } = useMemo(() => {
    if (historical.length === 0 && forecast.length === 0) {
      return {
        chartData: [] as ChartDatum[],
        firstForecastDate: undefined as string | undefined,
        yDomain: [0, 100] as [number, number],
      };
    }

    const rows: ChartDatum[] = historical.map((point, index) => {
      const isLastHistorical =
        index === historical.length - 1 && forecast.length > 0;
      return {
        date: point.date,
        historical: point.value,
        forecast: isLastHistorical ? point.value : null,
        isBridge: isLastHistorical,
      };
    });

    for (const point of forecast) {
      rows.push({
        date: point.date,
        historical: null,
        forecast: point.value,
        isBridge: false,
      });
    }

    let minVal = Number.POSITIVE_INFINITY;
    let maxVal = Number.NEGATIVE_INFINITY;
    for (const row of rows) {
      if (row.historical !== null && Number.isFinite(row.historical)) {
        minVal = Math.min(minVal, row.historical);
        maxVal = Math.max(maxVal, row.historical);
      }
      if (row.forecast !== null && Number.isFinite(row.forecast)) {
        minVal = Math.min(minVal, row.forecast);
        maxVal = Math.max(maxVal, row.forecast);
      }
    }

    const lowerBound = Number.isFinite(minVal)
      ? Math.max(0, Math.floor((minVal * 0.92) / 100) * 100)
      : 0;
    const upperBound = Number.isFinite(maxVal)
      ? Math.max(lowerBound + 100, Math.ceil((maxVal * 1.06) / 100) * 100)
      : 100;

    return {
      chartData: rows,
      firstForecastDate: forecast.length > 0 ? forecast[0].date : undefined,
      yDomain: [lowerBound, upperBound] as [number, number],
    };
  }, [historical, forecast]);

  return (
    <section
      aria-labelledby="chart-heading"
      className="bg-surface border border-black/10 rounded-lg"
    >
      <div className="px-5 py-4 border-b border-black/10 flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 id="chart-heading" className="text-[16px] font-semibold text-ink">
            Daily rental demand · {MODEL_LABELS[model]}
          </h2>
          <p className="text-[13px] text-muted tabular-nums mt-0.5">
            Last {historical.length || 60} days observed and {horizon}-day
            forward projection ({SCENARIO_TITLES[scenario]} scenario)
          </p>
        </div>

        <div
          aria-label="Chart legend"
          className="flex flex-wrap items-center gap-4 text-[13px] text-muted tabular-nums"
        >
          <span className="inline-flex items-center gap-2">
            <span
              aria-hidden="true"
              className="inline-block w-4 h-0.5 bg-muted"
            />
            Historical
          </span>
          <span className="inline-flex items-center gap-2">
            <span
              aria-hidden="true"
              className="inline-block w-4 h-0.5 bg-accent"
            />
            Forecast ({horizon}d) · {SCENARIO_LABELS[scenario]}
          </span>
        </div>
      </div>

      <div className="p-4 sm:p-5">
        {loading ? (
          <div
            aria-busy="true"
            aria-label="Loading demand chart"
            className="h-[360px] w-full rounded bg-black/[0.04] flex flex-col justify-between p-6"
          >
            <div className="h-px w-full bg-black/[0.06]" />
            <div className="h-px w-full bg-black/[0.06]" />
            <div className="h-px w-full bg-black/[0.06]" />
            <div className="h-px w-full bg-black/[0.06]" />
          </div>
        ) : chartData.length === 0 ? (
          <div className="h-[360px] w-full flex items-center justify-center text-[14px] text-muted">
            No demand series available for the selected model.
          </div>
        ) : (
          <div className="w-full h-[360px]">
            <ResponsiveContainer width="100%" height={360} minWidth={0}>
              <LineChart
                data={chartData}
                margin={{ top: 20, right: 16, left: 4, bottom: 8 }}
              >
                <CartesianGrid
                  stroke="rgba(20, 20, 22, 0.08)"
                  vertical={false}
                />
                <XAxis
                  dataKey="date"
                  tickFormatter={formatAxisDate}
                  minTickGap={48}
                  tick={{ fill: "#52525b", fontSize: 13 }}
                  axisLine={{ stroke: "rgba(20, 20, 22, 0.14)" }}
                  tickLine={false}
                  dy={6}
                />
                <YAxis
                  width={56}
                  domain={yDomain}
                  tickFormatter={(value: number) =>
                    Math.round(value).toLocaleString("en-US")
                  }
                  tick={{ fill: "#52525b", fontSize: 13 }}
                  axisLine={false}
                  tickLine={false}
                />
                <Tooltip
                  content={({ active, payload, label }) => (
                    <CustomTooltip
                      active={active}
                      payload={payload}
                      label={label}
                      scenario={scenario}
                    />
                  )}
                />
                {firstForecastDate ? (
                  <ReferenceLine
                    x={firstForecastDate}
                    stroke="rgba(20, 20, 22, 0.28)"
                    strokeDasharray="4 4"
                    label={{
                      value: "Forecast start",
                      position: "insideTopLeft",
                      fill: "#52525b",
                      fontSize: 13,
                      offset: 8,
                    }}
                  />
                ) : null}
                <Line
                  type="monotone"
                  dataKey="historical"
                  name="Historical"
                  stroke="#52525b"
                  strokeWidth={2}
                  dot={false}
                  activeDot={{ r: 4, fill: "#52525b", strokeWidth: 0 }}
                  connectNulls={false}
                  isAnimationActive={false}
                />
                <Line
                  type="monotone"
                  dataKey="forecast"
                  name={`Forecast (${SCENARIO_LABELS[scenario]})`}
                  stroke="#1d4ed8"
                  strokeWidth={2.5}
                  dot={false}
                  activeDot={{ r: 4, fill: "#1d4ed8", strokeWidth: 0 }}
                  connectNulls={false}
                  isAnimationActive={false}
                />
              </LineChart>
            </ResponsiveContainer>
          </div>
        )}
      </div>
    </section>
  );
}
