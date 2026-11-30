import {
  CapacityRow,
  CapacitySummary,
  HorizonOption,
  SCENARIO_LABELS,
  ScenarioOption,
  parseIsoDateParts,
} from "@/lib/api";

export interface CapacityTableProps {
  rows: CapacityRow[];
  summary: CapacitySummary | null;
  horizon: HorizonOption;
  scenario: ScenarioOption;
  loading: boolean;
}

const WEEKDAY_NAMES = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"] as const;

function formatWeekday(isoDate: string): string {
  const parsed = parseIsoDateParts(isoDate);
  if (!parsed) {
    return "";
  }
  const utcDay = new Date(
    Date.UTC(parsed.year, parsed.monthIndex, parsed.day),
  ).getUTCDay();
  return WEEKDAY_NAMES[utcDay] ?? "";
}

function formatDemand(value: number): string {
  return value.toLocaleString("en-US", {
    minimumFractionDigits: 1,
    maximumFractionDigits: 1,
  });
}

export default function CapacityTable({
  rows,
  summary,
  horizon,
  scenario,
  loading,
}: CapacityTableProps) {
  return (
    <section
      aria-labelledby="capacity-heading"
      className="bg-surface border border-black/10 rounded-lg overflow-hidden"
    >
      <div className="px-5 py-4 border-b border-black/10 flex flex-wrap items-baseline justify-between gap-2">
        <h2
          id="capacity-heading"
          className="text-[16px] font-semibold text-ink"
        >
          Daily capacity plan
        </h2>
        <span className="text-[13px] text-muted tabular-nums">
          {horizon}-day horizon · {SCENARIO_LABELS[scenario]}
        </span>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-left">
          <thead>
            <tr className="border-b border-black/10 bg-ground/60">
              <th
                scope="col"
                className="py-3 px-5 text-[13px] font-medium text-muted"
              >
                Date
              </th>
              <th
                scope="col"
                className="py-3 px-5 text-[13px] font-medium text-muted text-right"
              >
                Forecast Demand
              </th>
              <th
                scope="col"
                className="py-3 px-5 text-[13px] font-medium text-muted text-right"
              >
                Units Required
              </th>
            </tr>
          </thead>

          <tbody>
            {loading ? (
              Array.from({ length: 7 }, (_, index) => (
                <tr
                  key={index}
                  className="border-b border-black/10 last:border-b-0"
                >
                  <td className="py-3.5 px-5">
                    <div className="h-4 w-32 rounded bg-black/[0.06]" />
                  </td>
                  <td className="py-3.5 px-5">
                    <div className="ml-auto h-4 w-20 rounded bg-black/[0.06]" />
                  </td>
                  <td className="py-3.5 px-5">
                    <div className="ml-auto h-4 w-12 rounded bg-black/[0.06]" />
                  </td>
                </tr>
              ))
            ) : rows.length === 0 ? (
              <tr>
                <td
                  colSpan={3}
                  className="py-8 px-5 text-center text-[14px] text-muted"
                >
                  No capacity plan rows available.
                </td>
              </tr>
            ) : (
              rows.map((row) => {
                const weekday = formatWeekday(row.date);
                return (
                  <tr
                    key={row.date}
                    className="border-b border-black/10 last:border-b-0 hover:bg-black/[0.02] transition-colors"
                  >
                    <td className="py-3 px-5 text-[14px] text-ink tabular-nums whitespace-nowrap">
                      {row.date}
                      {weekday ? (
                        <span className="text-muted"> ({weekday})</span>
                      ) : null}
                    </td>
                    <td className="py-3 px-5 text-[14px] text-ink tabular-nums text-right whitespace-nowrap">
                      {formatDemand(row.forecast_demand)}
                    </td>
                    <td className="py-3 px-5 text-[14px] font-medium text-ink tabular-nums text-right whitespace-nowrap">
                      {row.units_required.toLocaleString("en-US")}
                    </td>
                  </tr>
                );
              })
            )}
          </tbody>
        </table>
      </div>

      {loading ? (
        <div
          aria-busy="true"
          aria-label="Loading capacity summary"
          className="border-t border-black/10 bg-ground px-5 py-4 grid grid-cols-1 sm:grid-cols-3 gap-4"
        >
          {[0, 1, 2].map((index) => (
            <div key={index} className="space-y-1.5">
              <div className="h-3.5 w-24 rounded bg-black/[0.06]" />
              <div className="h-5 w-16 rounded bg-black/[0.08]" />
            </div>
          ))}
        </div>
      ) : summary ? (
        <div className="border-t border-black/10 bg-ground px-5 py-4 space-y-3">
          <dl className="grid grid-cols-1 sm:grid-cols-3 gap-4">
            <div>
              <dt className="text-[13px] font-medium text-muted">Total Units</dt>
              <dd className="mt-0.5 text-[20px] font-semibold text-ink tabular-nums">
                {summary.total_units.toLocaleString("en-US")}
              </dd>
            </div>
            <div>
              <dt className="text-[13px] font-medium text-muted">Peak Units</dt>
              <dd className="mt-0.5 text-[20px] font-semibold text-ink tabular-nums">
                {summary.peak_units.toLocaleString("en-US")}
              </dd>
            </div>
            <div>
              <dt className="text-[13px] font-medium text-muted">
                Mean Units/Day
              </dt>
              <dd className="mt-0.5 text-[20px] font-semibold text-ink tabular-nums">
                {summary.mean_units.toFixed(1)}
              </dd>
            </div>
          </dl>

          <div className="pt-2.5 border-t border-black/10 flex flex-wrap items-center justify-between gap-2 text-[13px] text-muted tabular-nums">
            <span>
              Scenario: {SCENARIO_LABELS[summary.scenario]} (
              {summary.demand_multiplier.toFixed(2)}x demand)
            </span>
            <span>
              Rule: ceil(demand / {summary.rentals_per_unit.toFixed(0)}{" "}
              rentals/unit)
            </span>
          </div>
        </div>
      ) : null}
    </section>
  );
}
