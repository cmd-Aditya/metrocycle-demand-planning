"""Capacity scenario translation and threshold sensitivity for MetroCycle."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd

from metrocycle.config import (
    CapacityConfig,
    PipelineConfig,
    _normalize_positive_float_tuple,
    _validate_finite_float,
    _validate_int,
    _validate_non_empty_str,
    load_config,
)
from metrocycle.models.evaluate import _to_finite_float64_array

__all__ = [
    "SCENARIO_NAMES",
    "CapacityPlan",
    "build_capacity_scenarios",
    "compute_coverage_units",
    "compute_threshold_sensitivity",
]

SCENARIO_NAMES: tuple[Literal["lower", "base", "higher"], ...] = (
    "lower",
    "base",
    "higher",
)

_SCENARIO_DEMAND_COLUMNS: tuple[str, ...] = (
    "forecast_demand",
    "lower_demand",
    "base_demand",
    "higher_demand",
)
_SCENARIO_UNIT_COLUMNS: tuple[str, ...] = (
    "lower_units",
    "base_units",
    "higher_units",
)
_SCENARIO_COLUMNS: tuple[str, ...] = _SCENARIO_DEMAND_COLUMNS + _SCENARIO_UNIT_COLUMNS
_SUMMARY_COLUMNS: tuple[str, ...] = (
    "scenario",
    "demand_multiplier",
    "rentals_per_unit",
    "total_demand",
    "mean_demand",
    "peak_demand",
    "total_units",
    "mean_units",
    "peak_units",
)
_MAX_INT64_VALUE = int(np.iinfo(np.int64).max)
_MAX_SAFE_INT64_FLOAT = float(np.nextafter(np.float64(2**63), 0.0))


def _resolve_capacity_config(
    config: PipelineConfig | CapacityConfig | None,
) -> CapacityConfig:
    if config is None:
        return load_config().capacity
    if isinstance(config, PipelineConfig):
        return config.capacity
    if isinstance(config, CapacityConfig):
        return config
    raise ValueError(
        "config must be PipelineConfig, CapacityConfig, or None; "
        f"got {type(config).__name__}"
    )


def _format_threshold_column(threshold: float) -> str:
    value = _validate_finite_float(
        threshold, "threshold", min_value=0.0, strict_min=True
    )
    if value.is_integer():
        formatted = str(int(value))
    else:
        formatted = str(value).replace(".", "_")
    return f"units_at_{formatted}"


def _validate_rounding_rule(rounding_rule: object) -> Literal["ceil"]:
    if not isinstance(rounding_rule, str) or rounding_rule != "ceil":
        raise ValueError(
            f"Unsupported rounding_rule {rounding_rule!r}; expected 'ceil'"
        )
    return "ceil"


def _validate_negative_policy(
    policy: object,
) -> Literal["clamp_zero", "reject"]:
    if isinstance(policy, str):
        if policy == "clamp_zero":
            return "clamp_zero"
        if policy == "reject":
            return "reject"
    raise ValueError(
        f"Unsupported negative_forecast_policy {policy!r}; "
        "expected 'clamp_zero' or 'reject'"
    )


def _normalize_non_negative_demand(
    arr: np.ndarray,
    negative_forecast_policy: Literal["clamp_zero", "reject"],
    *,
    series_label: str = "demand",
) -> np.ndarray:
    policy = _validate_negative_policy(negative_forecast_policy)
    if policy == "reject" and bool((arr < 0.0).any()):
        raise ValueError(
            f"{series_label} must not contain negative values when "
            "negative_forecast_policy='reject'"
        )
    # Clamp negative values under 'clamp_zero' and strip -0.0 signbits.
    return np.where(arr <= 0.0, 0.0, arr)


def _compute_units_array(
    non_negative_demand: np.ndarray,
    rentals_per_unit: float,
    *,
    rounding_rule: Literal["ceil"],
    min_units: int,
) -> np.ndarray:
    _validate_rounding_rule(rounding_rule)
    threshold = _validate_finite_float(
        rentals_per_unit, "rentals_per_unit", min_value=0.0, strict_min=True
    )
    floor_units = _validate_int(
        min_units, "min_units", min_value=0, max_value=_MAX_INT64_VALUE
    )

    with np.errstate(over="ignore"):
        scaled = non_negative_demand / threshold
    if not np.isfinite(scaled).all():
        raise ValueError(
            "Scaled demand overflowed to non-finite values when dividing by "
            f"rentals_per_unit={threshold!r}"
        )

    units_float = np.ceil(scaled)
    if (
        not np.isfinite(units_float).all()
        or bool((units_float > _MAX_SAFE_INT64_FLOAT).any())
    ):
        raise ValueError("Computed unit counts exceed int64 range")

    units = units_float.astype(np.int64)
    if floor_units > 0:
        units = np.maximum(units, np.int64(floor_units))
    return units


def _validate_scenarios_frame(df: pd.DataFrame) -> None:
    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            f"scenarios must be a pd.DataFrame, got {type(df).__name__}"
        )
    if df.empty:
        raise ValueError("scenarios must not be empty")
    if tuple(df.columns) != _SCENARIO_COLUMNS:
        raise ValueError(
            f"scenarios columns must be {_SCENARIO_COLUMNS!r}, "
            f"got {tuple(df.columns)!r}"
        )
    for col in _SCENARIO_DEMAND_COLUMNS:
        if df[col].dtype != np.dtype("float64"):
            raise ValueError(
                f"scenarios[{col!r}] must have dtype float64, got {df[col].dtype}"
            )
        arr = df[col].to_numpy()
        if not np.isfinite(arr).all():
            raise ValueError(
                f"scenarios[{col!r}] must contain only finite values"
            )
        if bool((arr < 0.0).any()):
            raise ValueError(f"scenarios[{col!r}] must be non-negative")
    for col in _SCENARIO_UNIT_COLUMNS:
        if df[col].dtype != np.dtype("int64"):
            raise ValueError(
                f"scenarios[{col!r}] must have dtype int64, got {df[col].dtype}"
            )
        arr = df[col].to_numpy()
        if bool((arr < 0).any()):
            raise ValueError(f"scenarios[{col!r}] must be non-negative")


def _validate_sensitivity_frame(
    df: pd.DataFrame,
    config: CapacityConfig,
) -> None:
    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            f"sensitivity must be a pd.DataFrame, got {type(df).__name__}"
        )
    if df.empty:
        raise ValueError("sensitivity must not be empty")
    expected_cols = tuple(
        _format_threshold_column(t) for t in config.sensitivity_rentals_per_unit
    )
    if tuple(df.columns) != expected_cols:
        raise ValueError(
            f"sensitivity columns must be {expected_cols!r}, "
            f"got {tuple(df.columns)!r}"
        )
    for col in df.columns:
        if df[col].dtype != np.dtype("int64"):
            raise ValueError(
                f"sensitivity[{col!r}] must have dtype int64, got {df[col].dtype}"
            )
        arr = df[col].to_numpy()
        if bool((arr < 0).any()):
            raise ValueError(f"sensitivity[{col!r}] must be non-negative")


@dataclass(frozen=True)
class CapacityPlan:
    """Immutable capacity scenario outputs and threshold sensitivity table."""

    forecast_name: str
    scenarios: pd.DataFrame
    sensitivity: pd.DataFrame
    config: CapacityConfig

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "forecast_name",
            _validate_non_empty_str(self.forecast_name, "forecast_name"),
        )
        if not isinstance(self.config, CapacityConfig):
            raise ValueError(
                f"config must be a CapacityConfig instance, "
                f"got {type(self.config).__name__}"
            )
        _validate_scenarios_frame(self.scenarios)
        _validate_sensitivity_frame(self.sensitivity, self.config)
        if not self.scenarios.index.equals(self.sensitivity.index):
            raise ValueError(
                "scenarios and sensitivity must have identical aligned indices"
            )
        object.__setattr__(self, "scenarios", self.scenarios.copy(deep=True))
        object.__setattr__(self, "sensitivity", self.sensitivity.copy(deep=True))

    def to_dataframe(self, *, include_sensitivity: bool = True) -> pd.DataFrame:
        """Return a deep-copied DataFrame of scenario outputs and optional sensitivity."""
        if not isinstance(include_sensitivity, bool):
            raise ValueError(
                "include_sensitivity must be a bool, "
                f"got {type(include_sensitivity).__name__}"
            )
        out = self.scenarios.copy(deep=True)
        if not include_sensitivity:
            return out
        overlap = sorted(set(out.columns) & set(self.sensitivity.columns))
        if overlap:
            raise ValueError(
                "scenarios and sensitivity must not share column names; "
                f"overlapping column(s): {overlap}"
            )
        if not out.index.equals(self.sensitivity.index):
            raise ValueError(
                "scenarios and sensitivity must have identical aligned indices"
            )
        for col in self.sensitivity.columns:
            out[col] = self.sensitivity[col].to_numpy(dtype=np.int64, copy=True)
        return out

    def summary(self) -> pd.DataFrame:
        """Return aggregate demand and unit statistics across scenarios."""
        rows: list[dict[str, object]] = []
        for scenario_name in SCENARIO_NAMES:
            sc_cfg = self.config.scenarios[scenario_name]
            demand_arr = self.scenarios[f"{scenario_name}_demand"].to_numpy(
                dtype=np.float64
            )
            units_arr = self.scenarios[f"{scenario_name}_units"].to_numpy(
                dtype=np.int64
            )
            rows.append(
                {
                    "scenario": scenario_name,
                    "demand_multiplier": float(sc_cfg.demand_multiplier),
                    "rentals_per_unit": float(sc_cfg.rentals_per_unit),
                    "total_demand": float(np.sum(demand_arr)),
                    "mean_demand": float(np.mean(demand_arr)),
                    "peak_demand": float(np.max(demand_arr)),
                    "total_units": int(np.sum(units_arr)),
                    "mean_units": float(np.mean(units_arr)),
                    "peak_units": int(np.max(units_arr)),
                }
            )

        summary_df = pd.DataFrame(rows, columns=list(_SUMMARY_COLUMNS))
        for col in (
            "demand_multiplier",
            "rentals_per_unit",
            "total_demand",
            "mean_demand",
            "peak_demand",
            "mean_units",
        ):
            summary_df[col] = summary_df[col].astype("float64")
        for col in ("total_units", "peak_units"):
            summary_df[col] = summary_df[col].astype("int64")
        return summary_df


def compute_coverage_units(
    demand: pd.Series,
    rentals_per_unit: float,
    *,
    rounding_rule: Literal["ceil"] = "ceil",
    min_units: int = 0,
    negative_forecast_policy: Literal["clamp_zero", "reject"] = "clamp_zero",
    name: str | None = None,
) -> pd.Series:
    """Translate a demand Series into int64 unit counts for a single threshold."""
    arr = _to_finite_float64_array(demand, "demand")
    if name is not None:
        _validate_non_empty_str(name, "name")
    clamped = _normalize_non_negative_demand(
        arr, negative_forecast_policy, series_label="demand"
    )
    units = _compute_units_array(
        clamped,
        rentals_per_unit,
        rounding_rule=rounding_rule,
        min_units=min_units,
    )
    return pd.Series(units, index=demand.index.copy(), dtype="int64", name=name)


def compute_threshold_sensitivity(
    demand: pd.Series,
    thresholds: Sequence[float] | None = None,
    *,
    config: PipelineConfig | CapacityConfig | None = None,
) -> pd.DataFrame:
    """Compute int64 coverage unit counts across rental-per-unit thresholds."""
    cap_cfg = _resolve_capacity_config(config)
    resolved_thresholds = (
        cap_cfg.sensitivity_rentals_per_unit
        if thresholds is None
        else _normalize_positive_float_tuple(thresholds, "thresholds")
    )

    arr = _to_finite_float64_array(demand, "demand")
    clamped = _normalize_non_negative_demand(
        arr, cap_cfg.negative_forecast_policy, series_label="demand"
    )

    data: dict[str, np.ndarray] = {}
    for threshold in resolved_thresholds:
        col_name = _format_threshold_column(threshold)
        if col_name in data:
            raise ValueError(
                f"Thresholds produce duplicate column name {col_name!r}"
            )
        data[col_name] = _compute_units_array(
            clamped,
            threshold,
            rounding_rule=cap_cfg.rounding_rule,
            min_units=cap_cfg.min_units,
        )

    return pd.DataFrame(data, index=demand.index.copy(), dtype="int64")


def _resolve_forecast_name(forecast: pd.Series) -> str:
    if forecast.name is None:
        return "forecast"
    candidate = str(forecast.name).strip()
    return candidate if candidate else "forecast"


def build_capacity_scenarios(
    forecast: pd.Series,
    config: PipelineConfig | CapacityConfig | None = None,
) -> CapacityPlan:
    """Translate a demand forecast Series into scenarios and threshold sensitivity."""
    cap_cfg = _resolve_capacity_config(config)
    raw_arr = _to_finite_float64_array(forecast, "forecast")
    forecast_demand = _normalize_non_negative_demand(
        raw_arr, cap_cfg.negative_forecast_policy, series_label="forecast"
    )
    index = forecast.index.copy()

    scenario_demands: dict[str, np.ndarray] = {}
    scenario_units: dict[str, np.ndarray] = {}
    for scenario_name in SCENARIO_NAMES:
        sc_cfg = cap_cfg.scenarios[scenario_name]
        with np.errstate(over="ignore"):
            scaled_demand = forecast_demand * sc_cfg.demand_multiplier
        if not np.isfinite(scaled_demand).all():
            raise ValueError(
                f"Scenario {scenario_name!r} demand overflowed to non-finite "
                f"values with demand_multiplier={sc_cfg.demand_multiplier!r}"
            )
        # Eliminate -0.0 signbits after scaling.
        clean_demand = np.where(scaled_demand <= 0.0, 0.0, scaled_demand)
        scenario_demands[scenario_name] = clean_demand
        scenario_units[scenario_name] = _compute_units_array(
            clean_demand,
            sc_cfg.rentals_per_unit,
            rounding_rule=cap_cfg.rounding_rule,
            min_units=cap_cfg.min_units,
        )

    scenarios_df = pd.DataFrame(
        {
            "forecast_demand": forecast_demand,
            "lower_demand": scenario_demands["lower"],
            "base_demand": scenario_demands["base"],
            "higher_demand": scenario_demands["higher"],
            "lower_units": scenario_units["lower"],
            "base_units": scenario_units["base"],
            "higher_units": scenario_units["higher"],
        },
        index=index,
    )
    for col in _SCENARIO_DEMAND_COLUMNS:
        scenarios_df[col] = scenarios_df[col].astype("float64")
    for col in _SCENARIO_UNIT_COLUMNS:
        scenarios_df[col] = scenarios_df[col].astype("int64")

    base_demand_series = pd.Series(
        scenario_demands["base"],
        index=index,
        dtype="float64",
        name="base_demand",
    )
    sensitivity_df = compute_threshold_sensitivity(
        base_demand_series,
        config=cap_cfg,
    )

    return CapacityPlan(
        forecast_name=_resolve_forecast_name(forecast),
        scenarios=scenarios_df,
        sensitivity=sensitivity_df,
        config=cap_cfg,
    )
