"""Cached in-memory MetroCycle forecasting and capacity planning service."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import lru_cache
from types import MappingProxyType
from typing import cast

import numpy as np
import pandas as pd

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
from metrocycle.data import chronological_split, load_and_audit_day
from metrocycle.pipeline import (
    MODEL_KEYS,
    evaluate_all_models,
    generate_forward_forecast,
)

MAX_FORECAST_HORIZON = 30
HISTORICAL_WINDOW_DAYS = 60

_VALID_HORIZONS = (7, 14, 30)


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

    @classmethod
    def from_config(
        cls,
        config: PipelineConfig | None = None,
    ) -> MetroCycleService:
        """Fit models once, evaluate holdout metrics, and precompute 30-day plans."""
        cfg = load_config() if config is None else config
        audited_df = load_and_audit_day(cfg)
        split = chronological_split(audited_df, cfg)
        all_metrics, selected_model = evaluate_all_models(split, cfg)

        date_col = cfg.data.date_column
        target_col = cfg.data.target_column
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
                cfg,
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
        )

    def get_forecast(
        self,
        horizon: HorizonParam = 14,
        model: ModelName | None = None,
    ) -> ForecastResponse:
        """Return historical window, sliced forward forecast, and test metrics."""
        horizon_val = _validate_horizon(horizon)
        resolved_model = (
            self.selected_model if model is None else _validate_model(model)
        )
        return ForecastResponse(
            model=resolved_model,
            selected_model=self.selected_model,
            horizon=horizon_val,
            historical=list(self.historical),
            forecast=list(self.forecasts[resolved_model][:horizon_val]),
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


@lru_cache(maxsize=1)
def get_cached_service() -> MetroCycleService:
    """Return the singleton precomputed MetroCycleService instance."""
    return MetroCycleService.from_config()
