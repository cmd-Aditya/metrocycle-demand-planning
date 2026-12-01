import { MODEL_LABELS, MetricsSummary, ModelOption } from "@/lib/api";

export interface MetricCardProps {
  metrics: MetricsSummary | null;
  model: ModelOption;
  selectedModel?: ModelOption | null;
  loading: boolean;
}

export default function MetricCard({
  metrics,
  model,
  selectedModel,
  loading,
}: MetricCardProps) {
  const showRecommendedNote =
    selectedModel !== null &&
    selectedModel !== undefined &&
    selectedModel === model;

  return (
    <section
      aria-labelledby="metrics-heading"
      className="bg-surface border border-border rounded-card shadow-card overflow-hidden"
    >
      <div className="px-6 py-4 border-b border-border flex flex-wrap items-baseline justify-between gap-2">
        <h2
          id="metrics-heading"
          className="text-[16px] font-semibold text-text-primary"
        >
          Holdout accuracy · {MODEL_LABELS[model]}
        </h2>
        <span className="font-mono text-xs text-text-secondary tabular-nums">
          110-day holdout test
          {showRecommendedNote ? (
            <>
              {" · "}
              <span className="text-primary font-semibold">Selected default</span>
            </>
          ) : (
            ""
          )}
        </span>
      </div>

      {loading ? (
        <div
          aria-busy="true"
          aria-label="Loading holdout evaluation metrics"
          className="grid grid-cols-1 sm:grid-cols-3 divide-y sm:divide-y-0 sm:divide-x divide-border"
        >
          {[0, 1, 2].map((cell) => (
            <div key={cell} className="px-6 py-5 space-y-2.5">
              <div className="h-4 w-14 rounded-control bg-text-secondary/10" />
              <div className="h-8 w-24 rounded-control bg-text-secondary/15" />
              <div className="h-3.5 w-20 rounded-control bg-text-secondary/10" />
            </div>
          ))}
        </div>
      ) : metrics ? (
        <dl className="grid grid-cols-1 sm:grid-cols-3 divide-y sm:divide-y-0 sm:divide-x divide-border">
          <div className="px-6 py-5">
            <dt className="font-mono text-xs font-semibold uppercase tracking-wider text-text-secondary">
              MAE
            </dt>
            <dd className="mt-1.5 font-mono text-[28px] leading-tight font-semibold tracking-tight text-text-primary tabular-nums">
              {metrics.mae.toFixed(1)}
            </dd>
            <dd className="mt-1 text-[13px] text-text-secondary">rentals/day</dd>
          </div>

          <div className="px-6 py-5">
            <dt className="font-mono text-xs font-semibold uppercase tracking-wider text-text-secondary">
              RMSE
            </dt>
            <dd className="mt-1.5 font-mono text-[28px] leading-tight font-semibold tracking-tight text-text-primary tabular-nums">
              {metrics.rmse.toFixed(1)}
            </dd>
            <dd className="mt-1 text-[13px] text-text-secondary">rentals/day</dd>
          </div>

          <div className="px-6 py-5">
            <dt className="font-mono text-xs font-semibold uppercase tracking-wider text-text-secondary">
              WAPE
            </dt>
            <dd className="mt-1.5 font-mono text-[28px] leading-tight font-semibold tracking-tight text-text-primary tabular-nums">
              {(metrics.wape * 100).toFixed(1)}%
            </dd>
            <dd className="mt-1 text-[13px] text-text-secondary">
              weighted error
            </dd>
          </div>
        </dl>
      ) : (
        <div className="px-6 py-6 text-[14px] text-text-secondary">
          Holdout metrics unavailable.
        </div>
      )}
    </section>
  );
}
