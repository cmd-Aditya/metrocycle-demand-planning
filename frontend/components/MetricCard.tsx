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
      className="bg-surface border border-black/10 rounded-lg"
    >
      <div className="px-5 py-4 border-b border-black/10 flex flex-wrap items-baseline justify-between gap-2">
        <h2 id="metrics-heading" className="text-[16px] font-semibold text-ink">
          Holdout accuracy · {MODEL_LABELS[model]}
        </h2>
        <span className="text-[13px] text-muted tabular-nums">
          110-day holdout test
          {showRecommendedNote ? " · Selected default" : ""}
        </span>
      </div>

      {loading ? (
        <div
          aria-busy="true"
          aria-label="Loading holdout evaluation metrics"
          className="grid grid-cols-1 sm:grid-cols-3 divide-y sm:divide-y-0 sm:divide-x divide-black/10"
        >
          {[0, 1, 2].map((cell) => (
            <div key={cell} className="px-5 py-5 space-y-2.5">
              <div className="h-4 w-14 rounded bg-black/[0.06]" />
              <div className="h-8 w-24 rounded bg-black/[0.08]" />
              <div className="h-3.5 w-20 rounded bg-black/[0.05]" />
            </div>
          ))}
        </div>
      ) : metrics ? (
        <dl className="grid grid-cols-1 sm:grid-cols-3 divide-y sm:divide-y-0 sm:divide-x divide-black/10">
          <div className="px-5 py-5">
            <dt className="text-[13px] font-medium text-muted">MAE</dt>
            <dd className="mt-1.5 text-[28px] leading-tight font-semibold tracking-tight text-ink tabular-nums">
              {metrics.mae.toFixed(1)}
            </dd>
            <dd className="mt-1 text-[13px] text-muted">rentals/day</dd>
          </div>

          <div className="px-5 py-5">
            <dt className="text-[13px] font-medium text-muted">RMSE</dt>
            <dd className="mt-1.5 text-[28px] leading-tight font-semibold tracking-tight text-ink tabular-nums">
              {metrics.rmse.toFixed(1)}
            </dd>
            <dd className="mt-1 text-[13px] text-muted">rentals/day</dd>
          </div>

          <div className="px-5 py-5">
            <dt className="text-[13px] font-medium text-muted">WAPE</dt>
            <dd className="mt-1.5 text-[28px] leading-tight font-semibold tracking-tight text-ink tabular-nums">
              {(metrics.wape * 100).toFixed(1)}%
            </dd>
            <dd className="mt-1 text-[13px] text-muted">weighted error</dd>
          </div>
        </dl>
      ) : (
        <div className="px-5 py-6 text-[14px] text-muted">
          Holdout metrics unavailable.
        </div>
      )}
    </section>
  );
}
