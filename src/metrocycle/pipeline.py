"""End-to-end MetroCycle demand forecasting and capacity planning pipeline."""

from __future__ import annotations

import argparse
import json
import numbers
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd
from pandas.tseries.holiday import (
    AbstractHolidayCalendar,
    Holiday,
    USFederalHolidayCalendar,
    nearest_workday,
)

from metrocycle.capacity import CapacityPlan, build_capacity_scenarios
from metrocycle.config import DataContractConfig, PipelineConfig, load_config
from metrocycle.data import SplitResult, chronological_split, load_and_audit_day
from metrocycle.models import (
    evaluate_forecast,
    fit_hist_gradient_boosting,
    fit_ridge,
    moving_average_7,
    seasonal_naive,
)

__all__ = [
    "DCBikeHolidayCalendar",
    "MODEL_KEYS",
    "PipelineArtifacts",
    "build_future_calendar_frame",
    "evaluate_all_models",
    "generate_forward_forecast",
    "main",
    "run_pipeline",
]

ModelKey = Literal["seasonal_naive", "moving_average_7", "ridge", "hgbr"]
MODEL_KEYS: tuple[ModelKey, ...] = (
    "seasonal_naive",
    "moving_average_7",
    "ridge",
    "hgbr",
)

_DERIVABLE_CALENDAR_FEATURES = frozenset({"weekday", "mnth", "holiday", "workingday"})


def _validate_int_param(value: object, name: str, *, min_value: int = 1) -> int:
    if (
        isinstance(value, (bool, np.bool_))
        or not isinstance(value, numbers.Integral)
        or int(value) < min_value
    ):
        raise ValueError(
            f"{name} must be an integer >= {min_value} (not bool), "
            f"got {type(value).__name__}: {value!r}"
        )
    return int(value)


def _freeze_metrics_copy(
    metrics: Mapping[str, Mapping[str, Mapping[str, float]]],
) -> dict[str, dict[str, dict[str, float]]]:
    return {
        str(model_key): {
            str(split_name): {
                str(metric_name): float(value)
                for metric_name, value in metric_map.items()
            }
            for split_name, metric_map in split_map.items()
        }
        for model_key, split_map in metrics.items()
    }


@dataclass(frozen=True)
class PipelineArtifacts:
    """Immutable container for end-to-end MetroCycle pipeline outputs."""

    metrics_path: Path
    forecast_path: Path
    selected_model: str
    metrics: Mapping[str, Mapping[str, dict[str, float]]]
    forecast_plan: pd.DataFrame

    def __post_init__(self) -> None:
        if self.selected_model not in MODEL_KEYS:
            raise ValueError(
                f"selected_model must be one of {MODEL_KEYS!r}, "
                f"got {self.selected_model!r}"
            )
        if not isinstance(self.forecast_plan, pd.DataFrame):
            raise TypeError(
                "forecast_plan must be a pd.DataFrame, "
                f"got {type(self.forecast_plan).__name__}"
            )
        object.__setattr__(self, "metrics_path", Path(self.metrics_path))
        object.__setattr__(self, "forecast_path", Path(self.forecast_path))
        object.__setattr__(self, "metrics", _freeze_metrics_copy(self.metrics))
        object.__setattr__(self, "forecast_plan", self.forecast_plan.copy(deep=True))


class DCBikeHolidayCalendar(AbstractHolidayCalendar):
    """US federal holiday calendar augmented with DC Emancipation Day."""

    rules = [
        *USFederalHolidayCalendar.rules,
        Holiday(
            "DC Emancipation Day",
            month=4,
            day=16,
            observance=nearest_workday,
        ),
    ]


def _normalize_derivable_calendar_features(
    calendar_features: object,
    data_cfg: DataContractConfig,
) -> tuple[str, ...]:
    if isinstance(calendar_features, (str, bytes)) or not isinstance(
        calendar_features, Sequence
    ):
        raise ValueError(
            "calendar_features must be a sequence of feature names, "
            f"got {type(calendar_features).__name__}"
        )
    if not calendar_features:
        raise ValueError("calendar_features must not be empty")

    normalized: list[str] = []
    for idx, col in enumerate(calendar_features):
        if not isinstance(col, str) or not col.strip():
            raise ValueError(
                f"calendar_features[{idx}] must be a non-empty string, got {col!r}"
            )
        normalized.append(col)

    if len(set(normalized)) != len(normalized):
        raise ValueError("calendar_features must not contain duplicate columns")

    unsupported = [
        col for col in normalized if col not in _DERIVABLE_CALENDAR_FEATURES
    ]
    if unsupported:
        raise ValueError(
            "Unsupported non-derivable calendar feature(s): "
            f"{unsupported}; supported features are "
            f"{sorted(_DERIVABLE_CALENDAR_FEATURES)}"
        )

    missing_domains = [
        col for col in normalized if col not in data_cfg.categorical_domains
    ]
    if missing_domains:
        raise ValueError(
            "Missing categorical domain(s) in data_cfg.categorical_domains for "
            f"calendar feature(s): {missing_domains}"
        )

    return tuple(normalized)


def build_future_calendar_frame(
    last_date: pd.Timestamp,
    horizon: int,
    *,
    data_cfg: DataContractConfig,
    calendar_features: tuple[str, ...],
    start_index: int = 0,
) -> pd.DataFrame:
    """Build deterministic future calendar features matching the audited contract."""
    if not isinstance(last_date, pd.Timestamp) or pd.isna(last_date):
        raise ValueError(
            "last_date must be a valid non-null pd.Timestamp, "
            f"got {type(last_date).__name__}: {last_date!r}"
        )
    if last_date.tzinfo is not None or last_date.tz is not None:
        raise ValueError("last_date must be timezone-naive")
    if not isinstance(data_cfg, DataContractConfig):
        raise ValueError(
            "data_cfg must be a DataContractConfig instance, "
            f"got {type(data_cfg).__name__}"
        )

    horizon_int = _validate_int_param(horizon, "horizon", min_value=1)
    start_idx = _validate_int_param(start_index, "start_index", min_value=0)
    features = _normalize_derivable_calendar_features(calendar_features, data_cfg)

    start_date = last_date.normalize() + pd.Timedelta(days=1)
    dates = pd.date_range(start=start_date, periods=horizon_int, freq="D").as_unit(
        "ns"
    )
    index = pd.RangeIndex(start=start_idx, stop=start_idx + horizon_int, step=1)

    calendar = DCBikeHolidayCalendar()
    holiday_dates = (
        pd.DatetimeIndex(calendar.holidays(start=dates[0], end=dates[-1]))
        .normalize()
        .as_unit("ns")
    )

    weekday_vals = (dates.dayofweek.to_numpy(dtype=np.int64) + 1) % 7
    mnth_vals = dates.month.to_numpy(dtype=np.int64)
    holiday_vals = dates.isin(holiday_dates).astype(np.int64)
    is_weekend = np.isin(weekday_vals, (0, 6))
    workingday_vals = np.where(
        (~is_weekend) & (holiday_vals == 0),
        1,
        0,
    ).astype(np.int64)

    derived: dict[str, np.ndarray] = {
        "weekday": weekday_vals,
        "mnth": mnth_vals,
        "holiday": holiday_vals,
        "workingday": workingday_vals,
    }

    columns: dict[str, pd.Series] = {
        data_cfg.date_column: pd.Series(dates, index=index, dtype="datetime64[ns]"),
    }
    for col in features:
        domain = data_cfg.categorical_domains[col]
        vals = derived[col]
        unexpected = sorted(set(vals.tolist()) - set(domain))
        if unexpected:
            raise ValueError(
                f"Generated values {unexpected} for {col!r} fall outside "
                f"data_cfg.categorical_domains[{col!r}]={list(domain)}"
            )
        cat_dtype = pd.CategoricalDtype(
            categories=pd.Index(domain, dtype="int64"),
            ordered=False,
        )
        columns[col] = pd.Series(pd.Categorical(vals, dtype=cat_dtype), index=index)

    return pd.DataFrame(columns, index=index)


def _select_best_model(
    val_metrics_by_model: Mapping[str, Mapping[str, float]],
) -> ModelKey:
    """Select winning model strictly by validation WAPE, RMSE, MAE, then order."""
    return min(
        MODEL_KEYS,
        key=lambda model_key: (
            val_metrics_by_model[model_key]["wape"],
            val_metrics_by_model[model_key]["rmse"],
            val_metrics_by_model[model_key]["mae"],
            MODEL_KEYS.index(model_key),
        ),
    )


def evaluate_all_models(
    split: SplitResult,
    config: PipelineConfig,
) -> tuple[dict[str, dict[str, dict[str, float]]], str]:
    """Fit models on train, select on validation, and evaluate on holdout test."""
    if not isinstance(split, SplitResult):
        raise TypeError(f"split must be a SplitResult, got {type(split).__name__}")
    if not isinstance(config, PipelineConfig):
        raise TypeError(
            f"config must be a PipelineConfig, got {type(config).__name__}"
        )

    target_col = config.data.target_column

    ridge_model = fit_ridge(split.train, config)
    hgbr_model = fit_hist_gradient_boosting(split.train, config)

    val_horizon = len(split.val)
    val_predictions: dict[ModelKey, pd.Series] = {
        "seasonal_naive": seasonal_naive(split.train, val_horizon),
        "moving_average_7": moving_average_7(split.train, val_horizon),
        "ridge": ridge_model.predict_recursive(split.val),
        "hgbr": hgbr_model.predict_recursive(split.val),
    }

    val_metrics_only: dict[str, dict[str, float]] = {
        model_key: evaluate_forecast(
            split.val[target_col], val_predictions[model_key]
        )
        for model_key in MODEL_KEYS
    }
    # Select strictly from validation metrics before evaluating holdout test.
    selected_model = _select_best_model(val_metrics_only)

    train_val = pd.concat([split.train, split.val])
    test_horizon = len(split.test)
    test_predictions: dict[ModelKey, pd.Series] = {
        "seasonal_naive": seasonal_naive(train_val, test_horizon),
        "moving_average_7": moving_average_7(train_val, test_horizon),
        "ridge": ridge_model.predict_recursive(split.test, history_df=train_val),
        "hgbr": hgbr_model.predict_recursive(split.test, history_df=train_val),
    }

    metrics: dict[str, dict[str, dict[str, float]]] = {}
    for model_key in MODEL_KEYS:
        metrics[model_key] = {
            "val": dict(val_metrics_only[model_key]),
            "test": evaluate_forecast(
                split.test[target_col], test_predictions[model_key]
            ),
        }

    return metrics, selected_model


def generate_forward_forecast(
    audited_df: pd.DataFrame,
    model_name: Literal["seasonal_naive", "moving_average_7", "ridge", "hgbr"],
    horizon: int,
    config: PipelineConfig,
) -> tuple[pd.Series, CapacityPlan]:
    """Generate a contiguous forward forecast and scenario capacity plan."""
    if not isinstance(audited_df, pd.DataFrame):
        raise TypeError(
            f"audited_df must be a pd.DataFrame, got {type(audited_df).__name__}"
        )
    if audited_df.empty:
        raise ValueError("audited_df must not be empty")
    if model_name not in MODEL_KEYS:
        raise ValueError(
            f"model_name must be one of {MODEL_KEYS!r}, got {model_name!r}"
        )
    horizon_int = _validate_int_param(horizon, "horizon", min_value=1)
    if not isinstance(config, PipelineConfig):
        raise TypeError(
            f"config must be a PipelineConfig, got {type(config).__name__}"
        )

    date_col = config.data.date_column
    if date_col not in audited_df.columns:
        raise ValueError(
            f"audited_df is missing required date column {date_col!r}"
        )

    last_date = pd.Timestamp(audited_df[date_col].max())
    if pd.isna(last_date):
        raise ValueError(f"Column {date_col!r} in audited_df must not contain nulls")

    if (
        not isinstance(audited_df.index, pd.MultiIndex)
        and pd.api.types.is_integer_dtype(audited_df.index.dtype)
        and not pd.api.types.is_bool_dtype(audited_df.index.dtype)
    ):
        start_index = max(0, int(audited_df.index[-1]) + 1)
    else:
        start_index = 0

    future_df = build_future_calendar_frame(
        last_date,
        horizon_int,
        data_cfg=config.data,
        calendar_features=config.models.calendar_features,
        start_index=start_index,
    )

    if model_name == "seasonal_naive":
        raw_forecast = seasonal_naive(audited_df, horizon_int)
    elif model_name == "moving_average_7":
        raw_forecast = moving_average_7(audited_df, horizon_int)
    elif model_name == "ridge":
        ridge_model = fit_ridge(audited_df, config)
        raw_forecast = ridge_model.predict_recursive(
            future_df, history_df=audited_df
        )
    else:
        hgbr_model = fit_hist_gradient_boosting(audited_df, config)
        raw_forecast = hgbr_model.predict_recursive(
            future_df, history_df=audited_df
        )

    forecast_index = pd.DatetimeIndex(future_df[date_col], name="date")
    forecast = pd.Series(
        raw_forecast.to_numpy(dtype=np.float64),
        index=forecast_index,
        dtype="float64",
        name=model_name,
    )
    capacity_plan = build_capacity_scenarios(forecast, config)
    return forecast, capacity_plan


def _build_split_metadata(
    split: SplitResult,
    date_column: str,
) -> dict[str, dict[str, object]]:
    summary = split.summary(date_column=date_column)
    splits_meta: dict[str, dict[str, object]] = {}
    for _, row in summary.iterrows():
        split_name = str(row["split"])
        splits_meta[split_name] = {
            "n_days": int(row["n_days"]),
            "start_date": pd.Timestamp(row["start_date"]).strftime("%Y-%m-%d"),
            "end_date": pd.Timestamp(row["end_date"]).strftime("%Y-%m-%d"),
        }
    return splits_meta


def run_pipeline(
    config_path: Path | str | None = None,
    *,
    horizon: int = 14,
    output_dir: Path | str | None = None,
) -> PipelineArtifacts:
    """Execute the full pipeline and write deterministic metrics and forecast artifacts."""
    horizon_int = _validate_int_param(horizon, "horizon", min_value=1)
    config = load_config(config_path)

    resolved_output_dir = (
        config.project_root / "reports"
        if output_dir is None
        else Path(output_dir)
    )
    resolved_output_dir.mkdir(parents=True, exist_ok=True)

    audited_df = load_and_audit_day(config)
    split = chronological_split(audited_df, config)
    metrics, selected_model = evaluate_all_models(split, config)

    _, capacity_plan = generate_forward_forecast(
        audited_df,
        selected_model,  # type: ignore[arg-type]
        horizon_int,
        config,
    )

    plan_df = capacity_plan.to_dataframe()
    date_strings = pd.DatetimeIndex(plan_df.index).strftime("%Y-%m-%d")
    forecast_plan = plan_df.reset_index(drop=True)
    forecast_plan.insert(0, "model", selected_model)
    forecast_plan.insert(0, "date", date_strings)

    metrics_path = resolved_output_dir / "metrics.json"
    forecast_path = resolved_output_dir / "forecast.csv"

    metrics_payload = {
        "selected_model": selected_model,
        "selection_metric": "val.wape",
        "horizon": horizon_int,
        "splits": _build_split_metadata(split, config.data.date_column),
        "models": metrics,
    }
    metrics_text = json.dumps(metrics_payload, indent=2) + "\n"
    metrics_path.write_text(metrics_text, encoding="utf-8", newline="\n")
    forecast_plan.to_csv(forecast_path, index=False, lineterminator="\n")

    return PipelineArtifacts(
        metrics_path=metrics_path,
        forecast_path=forecast_path,
        selected_model=selected_model,
        metrics=metrics,
        forecast_plan=forecast_plan,
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run the MetroCycle demand forecasting and capacity pipeline.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional path to pipeline configuration YAML.",
    )
    parser.add_argument(
        "--horizon",
        type=int,
        default=14,
        help="Forward forecast horizon in days (default: 14).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory for metrics.json and forecast.csv (default: reports/).",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point for running the MetroCycle forecasting pipeline."""
    parser = _build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)
    run_pipeline(
        config_path=args.config,
        horizon=args.horizon,
        output_dir=args.output_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
