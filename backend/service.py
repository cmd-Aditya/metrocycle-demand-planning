"""Cached in-memory MetroCycle forecasting and capacity planning service."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
import threading
from types import MappingProxyType
from typing import cast

import numpy as np
import pandas as pd
import pandera.pandas as pa

from backend.schemas import (
    CapacityResponse,
    CapacityRow,
    CapacitySummary,
    ForecastResponse,
    HorizonParam,
    MetricsSummary,
    ModelName,
    ScenarioName,
    TimeSeriesPoint,
)
from metrocycle.capacity import SCENARIO_NAMES, CapacityPlan
from metrocycle.config import PipelineConfig, load_config
from metrocycle.data import (
    apply_day_dtypes,
    build_day_schema,
    chronological_split,
    load_and_audit_day,
    load_raw_day,
    validate_day_data,
)
from metrocycle.pipeline import (
    MODEL_KEYS,
    evaluate_all_models,
    generate_forward_forecast,
)

MAX_FORECAST_HORIZON = 30
HISTORICAL_WINDOW_DAYS = 60
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MIN_UPLOAD_ROWS = 21

_VALID_HORIZONS = (7, 14, 30)


class DatasetValidationError(ValueError):
    """Raised when an uploaded CSV fails contract, schema, or size validation."""

    def __init__(
        self,
        message: str,
        errors: Sequence[str] | None = None,
    ) -> None:
        cleaned_message = message.strip() or "Uploaded dataset validation failed."
        raw_errors = (cleaned_message,) if errors is None else errors
        normalized = tuple(
            err.strip() for err in raw_errors if isinstance(err, str) and err.strip()
        )
        if not normalized:
            normalized = (cleaned_message,)
        super().__init__(cleaned_message)
        self.errors: tuple[str, ...] = normalized


def _sanitize_error_text(text: str, csv_path: Path) -> str:
    """Strip temporary filesystem paths from user-facing validation errors."""
    sanitized = text.strip()
    candidates = (
        str(csv_path.resolve()),
        csv_path.resolve().as_posix(),
        str(csv_path),
        csv_path.as_posix(),
        csv_path.name,
    )
    for token in candidates:
        if token:
            sanitized = sanitized.replace(token, "uploaded CSV")
    return sanitized


def _format_dataset_error(exc: Exception, csv_path: Path) -> tuple[str, ...]:
    """Convert low-level CSV/Pandera exceptions into clean user-facing messages."""
    if isinstance(exc, pd.errors.EmptyDataError):
        return ("Uploaded CSV file contains no columns or data rows.",)

    if isinstance(exc, UnicodeDecodeError):
        return ("Uploaded CSV file must be UTF-8 encoded text.",)

    if isinstance(exc, pd.errors.ParserError):
        first_line = _sanitize_error_text(str(exc), csv_path).splitlines()[0].strip()
        return (f"Invalid CSV syntax: {first_line}",)

    if isinstance(exc, pa.errors.SchemaError):
        if exc.reason_code == pa.errors.SchemaErrorReason.COLUMN_NOT_IN_SCHEMA:
            raw_msg = _sanitize_error_text(str(exc), csv_path)
            col_prefix = raw_msg.split(" not in DataFrameSchema", maxsplit=1)[0].strip()
            return (f"Unexpected {col_prefix} in dataset schema.",)
        if exc.reason_code == pa.errors.SchemaErrorReason.SERIES_CONTAINS_DUPLICATES:
            col_name = exc.column_name or "dteday"
            return (f"Column {col_name!r} must not contain duplicate values.",)
        check_error = getattr(exc.check, "error", None)
        if isinstance(check_error, str) and check_error.strip():
            cleaned_check = _sanitize_error_text(check_error, csv_path)
            if exc.column_name and exc.column_name not in cleaned_check:
                return (
                    f"Column {exc.column_name!r} failed validation: {cleaned_check}",
                )
            return (cleaned_check,)
        first_line = _sanitize_error_text(str(exc), csv_path).splitlines()[0].strip()
        return (first_line or "Uploaded CSV failed schema validation.",)

    raw_msg = str(exc).strip()
    if ". You might want to try:" in raw_msg:
        raw_msg = raw_msg.split(". You might want to try:", maxsplit=1)[0].rstrip(".") + "."
    cleaned = _sanitize_error_text(raw_msg, csv_path)
    first_line = cleaned.splitlines()[0].strip() if cleaned else ""
    return (first_line or "Uploaded CSV failed validation.",)


def _validate_horizon(horizon: object) -> HorizonParam:
    if isinstance(horizon, bool) or horizon not in _VALID_HORIZONS:
        raise ValueError(
            f"horizon must be one of {_VALID_HORIZONS!r}, got {horizon!r}"
        )
    return cast(HorizonParam, horizon)


def _validate_model(model: object) -> ModelName:
    if not isinstance(model, str) or model not in MODEL_KEYS:
        raise ValueError(
            f"model must be one of {MODEL_KEYS!r}, got {model!r}"
        )
    return cast(ModelName, model)


def _validate_scenario(scenario: object) -> ScenarioName:
    if not isinstance(scenario, str) or scenario not in SCENARIO_NAMES:
        raise ValueError(
            f"scenario must be one of {SCENARIO_NAMES!r}, got {scenario!r}"
        )
    return cast(ScenarioName, scenario)


@dataclass(frozen=True)
class MetroCycleService:
    """Immutable precomputed service serving forecasts and capacity plans."""

    selected_model: ModelName
    historical: tuple[TimeSeriesPoint, ...]
    forecasts: Mapping[ModelName, tuple[TimeSeriesPoint, ...]]
    test_metrics: Mapping[ModelName, MetricsSummary]
    capacity_plans: Mapping[ModelName, CapacityPlan]
    rows_loaded: int = 0
    date_start: str = ""
    date_end: str = ""

    @classmethod
    def from_audited_df(
        cls,
        audited_df: pd.DataFrame,
        config: PipelineConfig,
    ) -> MetroCycleService:
        """Fit models, evaluate holdout metrics, and precompute 30-day plans."""
        split = chronological_split(audited_df, config)
        all_metrics, selected_model = evaluate_all_models(split, config)

        date_col = config.data.date_column
        target_col = config.data.target_column
        rows_loaded = len(audited_df)
        date_start = pd.Timestamp(audited_df[date_col].min()).strftime("%Y-%m-%d")
        date_end = pd.Timestamp(audited_df[date_col].max()).strftime("%Y-%m-%d")

        hist_window = audited_df.iloc[-HISTORICAL_WINDOW_DAYS:]
        historical = tuple(
            TimeSeriesPoint(
                date=pd.Timestamp(dt).strftime("%Y-%m-%d"),
                value=float(cnt),
            )
            for dt, cnt in zip(
                hist_window[date_col],
                hist_window[target_col],
                strict=True,
            )
        )

        test_metrics: dict[ModelName, MetricsSummary] = {}
        forecasts: dict[ModelName, tuple[TimeSeriesPoint, ...]] = {}
        capacity_plans: dict[ModelName, CapacityPlan] = {}

        for model_key in MODEL_KEYS:
            typed_key = cast(ModelName, model_key)
            test_scores = all_metrics[model_key]["test"]
            test_metrics[typed_key] = MetricsSummary(
                mae=float(test_scores["mae"]),
                rmse=float(test_scores["rmse"]),
                wape=float(test_scores["wape"]),
            )
            forecast_series, plan = generate_forward_forecast(
                audited_df,
                model_key,
                MAX_FORECAST_HORIZON,
                config,
            )
            forecasts[typed_key] = tuple(
                TimeSeriesPoint(
                    date=pd.Timestamp(dt).strftime("%Y-%m-%d"),
                    value=float(val),
                )
                for dt, val in forecast_series.items()
            )
            capacity_plans[typed_key] = plan

        return cls(
            selected_model=cast(ModelName, selected_model),
            historical=historical,
            forecasts=MappingProxyType(forecasts),
            test_metrics=MappingProxyType(test_metrics),
            capacity_plans=MappingProxyType(capacity_plans),
            rows_loaded=rows_loaded,
            date_start=date_start,
            date_end=date_end,
        )

    @classmethod
    def from_config(
        cls,
        config: PipelineConfig | None = None,
    ) -> MetroCycleService:
        """Fit models once from configured CSV and precompute 30-day plans."""
        cfg = load_config() if config is None else config
        audited_df = load_and_audit_day(cfg)
        return cls.from_audited_df(audited_df, cfg)

    @classmethod
    def from_csv_path(
        cls,
        csv_path: Path | str,
        config: PipelineConfig | None = None,
    ) -> MetroCycleService:
        """Validate an uploaded CSV file and construct a fresh MetroCycleService."""
        cfg = load_config() if config is None else config
        path = Path(csv_path)
        schema = build_day_schema(cfg.data)

        try:
            raw_df = load_raw_day(path, date_column=cfg.data.date_column)
            clean_df = apply_day_dtypes(raw_df, data_cfg=cfg.data)
            audited_df = validate_day_data(clean_df, schema=schema)
            if len(audited_df) < MIN_UPLOAD_ROWS:
                raise DatasetValidationError(
                    f"Dataset must contain at least {MIN_UPLOAD_ROWS} rows for "
                    f"chronological splitting and lag features, got {len(audited_df)}."
                )
            return cls.from_audited_df(audited_df, cfg)
        except DatasetValidationError:
            raise
        except (
            ValueError,
            pa.errors.SchemaError,
            pd.errors.ParserError,
            pd.errors.EmptyDataError,
            UnicodeDecodeError,
        ) as exc:
            errors = _format_dataset_error(exc, path)
            raise DatasetValidationError(errors[0], errors=errors) from exc

    def get_forecast(
        self,
        horizon: HorizonParam = 14,
        model: ModelName | None = None,
        scenario: ScenarioName = "base",
    ) -> ForecastResponse:
        """Return historical window, scenario-adjusted forecast, and test metrics."""
        horizon_val = _validate_horizon(horizon)
        scenario_val = _validate_scenario(scenario)
        resolved_model = (
            self.selected_model if model is None else _validate_model(model)
        )
        plan = self.capacity_plans[resolved_model]
        scenario_demand = plan.scenarios[f"{scenario_val}_demand"].iloc[:horizon_val]
        forecast = [
            TimeSeriesPoint(
                date=pd.Timestamp(dt).strftime("%Y-%m-%d"),
                value=float(demand),
            )
            for dt, demand in scenario_demand.items()
        ]
        return ForecastResponse(
            model=resolved_model,
            selected_model=self.selected_model,
            horizon=horizon_val,
            scenario=scenario_val,
            historical=list(self.historical),
            forecast=forecast,
            metrics=self.test_metrics[resolved_model],
        )

    def get_capacity(
        self,
        horizon: HorizonParam = 14,
        scenario: ScenarioName = "base",
        model: ModelName | None = None,
    ) -> CapacityResponse:
        """Return sliced capacity rows and summary strictly over ``horizon``."""
        horizon_val = _validate_horizon(horizon)
        scenario_val = _validate_scenario(scenario)
        resolved_model = (
            self.selected_model if model is None else _validate_model(model)
        )

        plan = self.capacity_plans[resolved_model]
        sliced = plan.scenarios.iloc[:horizon_val]
        sc_cfg = plan.config.scenarios[scenario_val]

        demand_arr = sliced[f"{scenario_val}_demand"].to_numpy(dtype=np.float64)
        units_arr = sliced[f"{scenario_val}_units"].to_numpy(dtype=np.int64)

        rows = [
            CapacityRow(
                date=pd.Timestamp(dt).strftime("%Y-%m-%d"),
                forecast_demand=float(demand),
                units_required=int(units),
            )
            for dt, demand, units in zip(
                sliced.index,
                demand_arr,
                units_arr,
                strict=True,
            )
        ]

        summary = CapacitySummary(
            scenario=scenario_val,
            demand_multiplier=float(sc_cfg.demand_multiplier),
            rentals_per_unit=float(sc_cfg.rentals_per_unit),
            total_demand=float(np.sum(demand_arr)),
            mean_demand=float(np.mean(demand_arr)),
            peak_demand=float(np.max(demand_arr)),
            total_units=int(np.sum(units_arr)),
            mean_units=float(np.mean(units_arr)),
            peak_units=int(np.max(units_arr)),
        )

        return CapacityResponse(
            model=resolved_model,
            selected_model=self.selected_model,
            horizon=horizon_val,
            scenario=scenario_val,
            rows=rows,
            summary=summary,
        )


_SERVICE_LOCK = threading.RLock()
_ACTIVE_SERVICE_OVERRIDE: MetroCycleService | None = None


@lru_cache(maxsize=1)
def get_cached_service() -> MetroCycleService:
    """Return the singleton precomputed MetroCycleService instance."""
    return MetroCycleService.from_config()


def get_active_service() -> MetroCycleService:
    """Return the active override service if uploaded, else the cached default."""
    with _SERVICE_LOCK:
        if _ACTIVE_SERVICE_OVERRIDE is not None:
            return _ACTIVE_SERVICE_OVERRIDE
        return get_cached_service()


def retrain_from_csv(
    csv_path: Path | str,
    config: PipelineConfig | None = None,
) -> tuple[MetroCycleService, int, str, str]:
    """Validate and retrain outside the lock, then atomically swap the service."""
    global _ACTIVE_SERVICE_OVERRIDE
    new_service = MetroCycleService.from_csv_path(csv_path, config=config)
    with _SERVICE_LOCK:
        _ACTIVE_SERVICE_OVERRIDE = new_service
    return (
        new_service,
        new_service.rows_loaded,
        new_service.date_start,
        new_service.date_end,
    )


def reset_active_service(*, clear_default_cache: bool = False) -> None:
    """Clear any uploaded service override and optionally reset the default cache."""
    global _ACTIVE_SERVICE_OVERRIDE
    with _SERVICE_LOCK:
        _ACTIVE_SERVICE_OVERRIDE = None
        if clear_default_cache:
            get_cached_service.cache_clear()
