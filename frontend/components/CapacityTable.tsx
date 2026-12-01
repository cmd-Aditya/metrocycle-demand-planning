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
      className="bg-surface border border-border rounded-card shadow-card overflow-hidden"
    >
      <div className="px-6 py-4 border-b border-border flex flex-wrap items-center justify-between gap-2">
        <h2
          id="capacity-heading"
          className="text-body-md font-semibold text-text-primary"
        >
          Daily capacity plan
        </h2>
        <span className="inline-flex items-center px-3 py-1 rounded-pill bg-accent/25 border border-primary/20 font-mono text-label-md uppercase tracking-wider text-text-primary tabular-nums">
          {horizon}-day horizon · {SCENARIO_LABELS[scenario]}
        </span>
      </div>

      <div className="overflow-x-auto">
        <table className="w-full border-collapse text-left">
          <thead>
            <tr className="border-b border-border bg-background/80">
              <th
                scope="col"
                className="py-3 px-6 font-mono text-label-md uppercase tracking-wider text-text-secondary"
              >
                Date
              </th>
              <th
                scope="col"
                className="py-3 px-6 font-mono text-label-md uppercase tracking-wider text-text-secondary text-right"
              >
                Forecast Demand
              </th>
              <th
                scope="col"
                className="py-3 px-6 font-mono text-label-md uppercase tracking-wider text-text-secondary text-right"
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
                  className="border-b border-border last:border-b-0"
                >
                  <td className="py-3.5 px-6">
                    <div className="h-4 w-32 rounded-control bg-text-secondary/15" />
                  </td>
                  <td className="py-3.5 px-6">
                    <div className="ml-auto h-4 w-20 rounded-control bg-text-secondary/15" />
                  </td>
                  <td className="py-3.5 px-6">
                    <div className="ml-auto h-4 w-12 rounded-control bg-text-secondary/15" />
                  </td>
                </tr>
              ))
            ) : rows.length === 0 ? (
              <tr>
                <td
                  colSpan={3}
                  className="py-8 px-6 text-center text-[14px] text-text-secondary"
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
                    className="border-b border-border last:border-b-0 hover:bg-accent/15 transition-colors"
                  >
                    <td className="py-3 px-6 font-mono text-[13px] text-text-primary tabular-nums whitespace-nowrap">
                      {row.date}
                      {weekday ? (
                        <span className="text-text-secondary"> ({weekday})</span>
                      ) : null}
                    </td>
                    <td className="py-3 px-6 font-mono text-[13px] text-text-primary tabular-nums text-right whitespace-nowrap">
                      {formatDemand(row.forecast_demand)}
                    </td>
                    <td className="py-3 px-6 font-mono text-[13px] font-semibold text-text-primary tabular-nums text-right whitespace-nowrap">
                      <span className="inline-flex items-center justify-center min-w-[2.25rem] px-2.5 py-0.5 rounded-pill bg-background border border-border text-text-primary">
                        {row.units_required.toLocaleString("en-US")}
                      </span>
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
          className="border-t border-border bg-background px-6 py-5 grid grid-cols-1 sm:grid-cols-3 gap-4"
        >
          {[0, 1, 2].map((index) => (
            <div key={index} className="space-y-1.5">
              <div className="h-3.5 w-24 rounded-control bg-text-secondary/10" />
              <div className="h-5 w-16 rounded-control bg-text-secondary/15" />
            </div>
          ))}
        </div>
      ) : summary ? (
        <div className="border-t border-border bg-background px-6 py-5 space-y-3">
          <dl className="grid grid-cols-1 sm:grid-cols-3 gap-4">
            <div>
              <dt className="font-mono text-label-md uppercase tracking-wider text-text-secondary">
                Total Units
              </dt>
              <dd className="mt-1 font-mono text-[20px] font-semibold text-text-primary tabular-nums">
                {summary.total_units.toLocaleString("en-US")}
              </dd>
            </div>
            <div>
              <dt className="font-mono text-label-md uppercase tracking-wider text-text-secondary">
                Peak Units
              </dt>
              <dd className="mt-1 font-mono text-[20px] font-semibold text-primary tabular-nums">
                {summary.peak_units.toLocaleString("en-US")}
              </dd>
            </div>
            <div>
              <dt className="font-mono text-label-md uppercase tracking-wider text-text-secondary">
                Mean Units/Day
              </dt>
              <dd className="mt-1 font-mono text-[20px] font-semibold text-text-primary tabular-nums">
                {summary.mean_units.toFixed(1)}
              </dd>
            </div>
          </dl>

          <div className="pt-3 border-t border-border flex flex-wrap items-center justify-between gap-2 font-mono text-label-md text-text-secondary tabular-nums">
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
