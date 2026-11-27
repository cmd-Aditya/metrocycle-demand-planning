"""Typed configuration loader and data contract definitions for MetroCycle."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

import yaml

__all__ = [
    "CapacityConfig",
    "DataContractConfig",
    "HistGradientBoostingConfig",
    "ModelsConfig",
    "PathsConfig",
    "PipelineConfig",
    "RidgeConfig",
    "ScenarioConfig",
    "SplitConfig",
    "find_project_root",
    "load_config",
]

_REQUIRED_SECTIONS = ("paths", "data", "split", "models", "capacity")
_REQUIRED_PATHS_KEYS = ("raw_day_csv",)
_REQUIRED_DATA_KEYS = (
    "date_column",
    "date_format",
    "drop_columns",
    "target_column",
    "count_columns",
    "continuous_columns",
    "categorical_domains",
    "ordered_categorical_domains",
)
_REQUIRED_SPLIT_KEYS = (
    "train_ratio",
    "val_ratio",
    "test_ratio",
    "rounding_strategy",
)
_REQUIRED_MODELS_KEYS = (
    "random_state",
    "calendar_features",
    "lag_steps",
    "ridge",
    "hist_gradient_boosting",
)
_REQUIRED_RIDGE_KEYS = ("alpha",)
_REQUIRED_HGB_KEYS = (
    "max_iter",
    "learning_rate",
    "max_depth",
    "min_samples_leaf",
    "l2_regularization",
)
_REQUIRED_CAPACITY_KEYS = (
    "rounding_rule",
    "negative_forecast_policy",
    "min_units",
    "scenarios",
    "sensitivity_rentals_per_unit",
)
_REQUIRED_SCENARIO_NAMES = ("lower", "base", "higher")
_REQUIRED_SCENARIO_KEYS = ("demand_multiplier", "rentals_per_unit")


def _validate_non_empty_str(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string, got {value!r}")
    return value


def _validate_int(
    value: object,
    field_name: str,
    *,
    min_value: int | None = None,
    max_value: int | None = None,
) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"{field_name} must be an integer (not bool), "
            f"got {type(value).__name__}: {value!r}"
        )
    if min_value is not None and value < min_value:
        raise ValueError(f"{field_name} must be >= {min_value}, got {value!r}")
    if max_value is not None and value > max_value:
        raise ValueError(f"{field_name} must be <= {max_value}, got {value!r}")
    return value


def _validate_finite_float(
    value: object,
    field_name: str,
    *,
    min_value: float | None = None,
    strict_min: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"{field_name} must be a finite number, "
            f"got {type(value).__name__}: {value!r}"
        )
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{field_name} must be finite, got {value!r}")
    if min_value is not None:
        if strict_min and num <= min_value:
            raise ValueError(f"{field_name} must be > {min_value}, got {num!r}")
        if not strict_min and num < min_value:
            raise ValueError(f"{field_name} must be >= {min_value}, got {num!r}")
    return num


def _find_duplicates(values: Iterable[Any]) -> list[Any]:
    seen: set[Any] = set()
    duplicates: set[Any] = set()
    for value in values:
        if value in seen:
            duplicates.add(value)
        else:
            seen.add(value)
    return sorted(duplicates)


def _normalize_unique_tuple(
    values: object,
    field_name: str,
    item_validator: Callable[[object, str], Any],
    *,
    type_label: str,
    allow_empty: bool = False,
) -> tuple[Any, ...]:
    if not isinstance(values, (tuple, list)):
        raise ValueError(
            f"{field_name} must be a sequence of {type_label}, "
            f"got {type(values).__name__}"
        )
    normalized = tuple(
        item_validator(item, f"{field_name}[{idx}]")
        for idx, item in enumerate(values)
    )
    if not allow_empty and not normalized:
        raise ValueError(f"{field_name} must not be empty")
    duplicates = _find_duplicates(normalized)
    if duplicates:
        raise ValueError(
            f"{field_name} must not contain duplicate value(s): {duplicates}"
        )
    return normalized


def _normalize_str_tuple(
    values: object,
    field_name: str,
    *,
    allow_empty: bool = False,
) -> tuple[str, ...]:
    return _normalize_unique_tuple(
        values,
        field_name,
        _validate_non_empty_str,
        type_label="strings",
        allow_empty=allow_empty,
    )


def _normalize_positive_int_tuple(
    values: object,
    field_name: str,
) -> tuple[int, ...]:
    return _normalize_unique_tuple(
        values,
        field_name,
        lambda item, label: _validate_int(item, label, min_value=1),
        type_label="positive integers",
        allow_empty=False,
    )


def _normalize_positive_float_tuple(
    values: object,
    field_name: str,
) -> tuple[float, ...]:
    return _normalize_unique_tuple(
        values,
        field_name,
        lambda item, label: _validate_finite_float(
            item, label, min_value=0.0, strict_min=True
        ),
        type_label="positive numbers",
        allow_empty=False,
    )


def _normalize_domain_mapping(
    raw_map: object,
    field_name: str,
    *,
    allow_empty: bool = False,
) -> Mapping[str, tuple[int, ...]]:
    if not isinstance(raw_map, Mapping):
        raise ValueError(
            f"{field_name} must be a mapping, got {type(raw_map).__name__}"
        )
    if not allow_empty and not raw_map:
        raise ValueError(f"{field_name} must not be empty")
    normalized: dict[str, tuple[int, ...]] = {}
    for key, domain in raw_map.items():
        col_name = _validate_non_empty_str(key, f"{field_name} key")
        if not isinstance(domain, (tuple, list)) or len(domain) == 0:
            raise ValueError(
                f"{field_name}[{col_name!r}] must be a non-empty sequence of integers"
            )
        validated_items: list[int] = []
        for item in domain:
            if isinstance(item, bool) or not isinstance(item, int):
                raise ValueError(
                    f"{field_name}[{col_name!r}] must contain only integers, "
                    f"got {type(item).__name__}: {item!r}"
                )
            validated_items.append(item)
        duplicates = _find_duplicates(validated_items)
        if duplicates:
            raise ValueError(
                f"{field_name}[{col_name!r}] must not contain duplicate value(s): "
                f"{duplicates}"
            )
        normalized[col_name] = tuple(validated_items)
    return MappingProxyType(normalized)


def _normalize_path(value: object, field_name: str) -> Path:
    if isinstance(value, str):
        _validate_non_empty_str(value, field_name)
        path = Path(value)
    elif isinstance(value, Path):
        path = value
    else:
        raise ValueError(
            f"{field_name} must be a Path or str, got {type(value).__name__}"
        )

    if path == Path(".") or str(path) in ("", "."):
        raise ValueError(f"{field_name} must not be empty or '.', got {value!r}")
    return path


@dataclass(frozen=True)
class PathsConfig:
    """Resolved filesystem paths for the MetroCycle pipeline."""

    raw_day_csv: Path

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "raw_day_csv",
            _normalize_path(self.raw_day_csv, "paths.raw_day_csv"),
        )


@dataclass(frozen=True)
class DataContractConfig:
    """Immutable schema and domain contract for the MetroCycle daily dataset."""

    date_column: str
    date_format: str
    drop_columns: tuple[str, ...]
    target_column: str
    count_columns: tuple[str, ...]
    continuous_columns: tuple[str, ...]
    categorical_domains: Mapping[str, tuple[int, ...]]
    ordered_categorical_domains: Mapping[str, tuple[int, ...]]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "date_column",
            _validate_non_empty_str(self.date_column, "data.date_column"),
        )
        object.__setattr__(
            self,
            "date_format",
            _validate_non_empty_str(self.date_format, "data.date_format"),
        )
        object.__setattr__(
            self,
            "drop_columns",
            _normalize_str_tuple(
                self.drop_columns, "data.drop_columns", allow_empty=True
            ),
        )
        object.__setattr__(
            self,
            "target_column",
            _validate_non_empty_str(self.target_column, "data.target_column"),
        )
        object.__setattr__(
            self,
            "count_columns",
            _normalize_str_tuple(self.count_columns, "data.count_columns"),
        )
        object.__setattr__(
            self,
            "continuous_columns",
            _normalize_str_tuple(self.continuous_columns, "data.continuous_columns"),
        )
        object.__setattr__(
            self,
            "categorical_domains",
            _normalize_domain_mapping(
                self.categorical_domains, "data.categorical_domains"
            ),
        )
        object.__setattr__(
            self,
            "ordered_categorical_domains",
            _normalize_domain_mapping(
                self.ordered_categorical_domains,
                "data.ordered_categorical_domains",
            ),
        )

        if self.target_column not in self.count_columns:
            raise ValueError(
                f"data.target_column ({self.target_column!r}) must be in "
                f"data.count_columns ({self.count_columns!r})"
            )

        feature_groups: tuple[tuple[str, frozenset[str]], ...] = (
            ("data.count_columns", frozenset(self.count_columns)),
            ("data.continuous_columns", frozenset(self.continuous_columns)),
            ("data.categorical_domains", frozenset(self.categorical_domains.keys())),
            (
                "data.ordered_categorical_domains",
                frozenset(self.ordered_categorical_domains.keys()),
            ),
        )

        for group_name, cols in feature_groups:
            if self.date_column in cols:
                raise ValueError(
                    f"data.date_column ({self.date_column!r}) must not appear in "
                    f"{group_name}"
                )

        for idx, (name_a, cols_a) in enumerate(feature_groups):
            for name_b, cols_b in feature_groups[idx + 1 :]:
                overlap = sorted(cols_a & cols_b)
                if overlap:
                    raise ValueError(
                        f"{name_a} and {name_b} must be disjoint; "
                        f"overlapping column(s): {overlap}"
                    )

        drop_set = frozenset(self.drop_columns)
        if self.date_column in drop_set:
            raise ValueError(
                f"data.drop_columns must not contain data.date_column "
                f"({self.date_column!r})"
            )
        for group_name, cols in feature_groups:
            overlap = sorted(drop_set & cols)
            if overlap:
                raise ValueError(
                    f"data.drop_columns and {group_name} must be disjoint; "
                    f"overlapping column(s): {overlap}"
                )


@dataclass(frozen=True)
class SplitConfig:
    """Chronological train/validation/test split configuration."""

    train_ratio: float
    val_ratio: float
    test_ratio: float
    rounding_strategy: Literal["cumulative"] = "cumulative"

    def __post_init__(self) -> None:
        for field_name in ("train_ratio", "val_ratio", "test_ratio"):
            raw_val = getattr(self, field_name)
            if isinstance(raw_val, bool) or not isinstance(raw_val, (int, float)):
                raise ValueError(
                    f"split.{field_name} must be a finite number, "
                    f"got {type(raw_val).__name__}: {raw_val!r}"
                )
            ratio = float(raw_val)
            if not math.isfinite(ratio):
                raise ValueError(f"split.{field_name} must be finite, got {raw_val!r}")
            if ratio <= 0.0 or ratio >= 1.0:
                raise ValueError(
                    f"split.{field_name} must be strictly between 0 and 1, "
                    f"got {ratio!r}"
                )
            object.__setattr__(self, field_name, ratio)

        ratio_sum = self.train_ratio + self.val_ratio + self.test_ratio
        if abs(ratio_sum - 1.0) > 1e-9:
            raise ValueError(
                f"Split ratios must sum to 1.0 (tolerance 1e-9), got {ratio_sum!r}"
            )

        if self.rounding_strategy != "cumulative":
            raise ValueError(
                f"Unsupported split.rounding_strategy {self.rounding_strategy!r}; "
                "expected 'cumulative'"
            )


@dataclass(frozen=True)
class RidgeConfig:
    """Hyperparameters for the Ridge regression forecasting model."""

    alpha: float

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "alpha",
            _validate_finite_float(
                self.alpha,
                "models.ridge.alpha",
                min_value=0.0,
                strict_min=True,
            ),
        )


@dataclass(frozen=True)
class HistGradientBoostingConfig:
    """Hyperparameters for the HistGradientBoostingRegressor model."""

    max_iter: int
    learning_rate: float
    max_depth: int | None
    min_samples_leaf: int
    l2_regularization: float

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "max_iter",
            _validate_int(
                self.max_iter,
                "models.hist_gradient_boosting.max_iter",
                min_value=1,
            ),
        )
        object.__setattr__(
            self,
            "learning_rate",
            _validate_finite_float(
                self.learning_rate,
                "models.hist_gradient_boosting.learning_rate",
                min_value=0.0,
                strict_min=True,
            ),
        )
        if self.max_depth is not None:
            object.__setattr__(
                self,
                "max_depth",
                _validate_int(
                    self.max_depth,
                    "models.hist_gradient_boosting.max_depth",
                    min_value=1,
                ),
            )
        object.__setattr__(
            self,
            "min_samples_leaf",
            _validate_int(
                self.min_samples_leaf,
                "models.hist_gradient_boosting.min_samples_leaf",
                min_value=1,
            ),
        )
        object.__setattr__(
            self,
            "l2_regularization",
            _validate_finite_float(
                self.l2_regularization,
                "models.hist_gradient_boosting.l2_regularization",
                min_value=0.0,
                strict_min=False,
            ),
        )


@dataclass(frozen=True)
class ModelsConfig:
    """Feature and hyperparameter configuration for learned models."""

    random_state: int
    calendar_features: tuple[str, ...]
    lag_steps: tuple[int, ...]
    ridge: RidgeConfig
    hist_gradient_boosting: HistGradientBoostingConfig

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "random_state",
            _validate_int(
                self.random_state,
                "models.random_state",
                min_value=0,
                max_value=2**32 - 1,
            ),
        )
        object.__setattr__(
            self,
            "calendar_features",
            _normalize_str_tuple(
                self.calendar_features, "models.calendar_features"
            ),
        )
        object.__setattr__(
            self,
            "lag_steps",
            _normalize_positive_int_tuple(self.lag_steps, "models.lag_steps"),
        )
        if not isinstance(self.ridge, RidgeConfig):
            raise ValueError("models.ridge must be a RidgeConfig instance")
        if not isinstance(
            self.hist_gradient_boosting, HistGradientBoostingConfig
        ):
            raise ValueError(
                "models.hist_gradient_boosting must be a "
                "HistGradientBoostingConfig instance"
            )


@dataclass(frozen=True)
class ScenarioConfig:
    """Demand multiplier and per-unit rental capacity for one scenario."""

    demand_multiplier: float
    rentals_per_unit: float

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "demand_multiplier",
            _validate_finite_float(
                self.demand_multiplier,
                "capacity.scenarios.demand_multiplier",
                min_value=0.0,
                strict_min=True,
            ),
        )
        object.__setattr__(
            self,
            "rentals_per_unit",
            _validate_finite_float(
                self.rentals_per_unit,
                "capacity.scenarios.rentals_per_unit",
                min_value=0.0,
                strict_min=True,
            ),
        )


@dataclass(frozen=True)
class CapacityConfig:
    """Configuration for translating demand forecasts into unit capacity plans."""

    scenarios: Mapping[str, ScenarioConfig]
    rounding_rule: Literal["ceil"] = "ceil"
    negative_forecast_policy: Literal["clamp_zero", "reject"] = "clamp_zero"
    min_units: int = 0
    sensitivity_rentals_per_unit: tuple[float, ...] = (200.0, 250.0, 300.0)

    def __post_init__(self) -> None:
        if not isinstance(self.rounding_rule, str) or self.rounding_rule != "ceil":
            raise ValueError(
                f"Unsupported capacity.rounding_rule {self.rounding_rule!r}; "
                "expected 'ceil'"
            )
        if (
            not isinstance(self.negative_forecast_policy, str)
            or self.negative_forecast_policy not in ("clamp_zero", "reject")
        ):
            raise ValueError(
                "Unsupported capacity.negative_forecast_policy "
                f"{self.negative_forecast_policy!r}; expected 'clamp_zero' or 'reject'"
            )
        object.__setattr__(
            self,
            "min_units",
            _validate_int(self.min_units, "capacity.min_units", min_value=0),
        )
        if not isinstance(self.scenarios, Mapping):
            raise ValueError(
                "capacity.scenarios must be a mapping, "
                f"got {type(self.scenarios).__name__}"
            )
        missing = [
            name for name in _REQUIRED_SCENARIO_NAMES if name not in self.scenarios
        ]
        if missing:
            raise ValueError(
                f"capacity.scenarios is missing required scenario(s): {missing}"
            )
        extra = sorted(
            (k for k in self.scenarios if k not in _REQUIRED_SCENARIO_NAMES),
            key=str,
        )
        if extra:
            raise ValueError(
                f"capacity.scenarios has unexpected scenario(s): {extra}"
            )
        frozen_scenarios: dict[str, ScenarioConfig] = {}
        for name in _REQUIRED_SCENARIO_NAMES:
            sc = self.scenarios[name]
            if not isinstance(sc, ScenarioConfig):
                raise ValueError(
                    f"capacity.scenarios[{name!r}] must be a ScenarioConfig "
                    f"instance, got {type(sc).__name__}"
                )
            frozen_scenarios[name] = sc
        object.__setattr__(self, "scenarios", MappingProxyType(frozen_scenarios))
        object.__setattr__(
            self,
            "sensitivity_rentals_per_unit",
            _normalize_positive_float_tuple(
                self.sensitivity_rentals_per_unit,
                "capacity.sensitivity_rentals_per_unit",
            ),
        )


def _default_capacity_config() -> CapacityConfig:
    return CapacityConfig(
        scenarios={
            "lower": ScenarioConfig(
                demand_multiplier=0.90,
                rentals_per_unit=250.0,
            ),
            "base": ScenarioConfig(
                demand_multiplier=1.00,
                rentals_per_unit=250.0,
            ),
            "higher": ScenarioConfig(
                demand_multiplier=1.10,
                rentals_per_unit=250.0,
            ),
        },
        rounding_rule="ceil",
        negative_forecast_policy="clamp_zero",
        min_units=0,
        sensitivity_rentals_per_unit=(200.0, 250.0, 300.0),
    )


@dataclass(frozen=True)
class PipelineConfig:
    """Top-level immutable configuration for the MetroCycle pipeline."""

    paths: PathsConfig
    data: DataContractConfig
    split: SplitConfig
    models: ModelsConfig
    project_root: Path
    capacity: CapacityConfig = field(default_factory=_default_capacity_config)

    def __post_init__(self) -> None:
        if not isinstance(self.paths, PathsConfig):
            raise ValueError("paths must be a PathsConfig instance")
        if not isinstance(self.data, DataContractConfig):
            raise ValueError("data must be a DataContractConfig instance")
        if not isinstance(self.split, SplitConfig):
            raise ValueError("split must be a SplitConfig instance")
        if not isinstance(self.models, ModelsConfig):
            raise ValueError("models must be a ModelsConfig instance")
        if not isinstance(self.capacity, CapacityConfig):
            raise ValueError("capacity must be a CapacityConfig instance")
        object.__setattr__(
            self,
            "project_root",
            _normalize_path(self.project_root, "project_root"),
        )

        calendar_set = frozenset(self.models.calendar_features)
        forbidden_cols = (
            {self.data.date_column}
            | frozenset(self.data.count_columns)
            | frozenset(self.data.continuous_columns)
            | frozenset(self.data.drop_columns)
        )
        overlap = sorted(calendar_set & forbidden_cols)
        if overlap:
            raise ValueError(
                "models.calendar_features must not overlap data.date_column, "
                "data.count_columns, data.continuous_columns, or "
                f"data.drop_columns; overlapping column(s): {overlap}"
            )

        categorical_cols = frozenset(self.data.categorical_domains.keys()) | frozenset(
            self.data.ordered_categorical_domains.keys()
        )
        unknown = sorted(calendar_set - categorical_cols)
        if unknown:
            raise ValueError(
                "models.calendar_features must belong to data.categorical_domains "
                "or data.ordered_categorical_domains; unknown column(s): "
                f"{unknown}"
            )


def find_project_root(start_path: Path | None = None) -> Path:
    """Locate the repository root by walking parents for ``pyproject.toml``."""
    origin = (
        Path(__file__).resolve().parent
        if start_path is None
        else Path(start_path).resolve()
    )
    search_dir = origin.parent if origin.is_file() else origin
    for candidate in (search_dir, *search_dir.parents):
        if (candidate / "pyproject.toml").is_file():
            return candidate
    raise FileNotFoundError(
        f"Could not find 'pyproject.toml' in {search_dir} or any parent directory"
    )


def _require_mapping(value: object, section_name: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(
            f"Config section {section_name!r} must be a mapping, "
            f"got {type(value).__name__}"
        )
    return value


def _require_section(raw_cfg: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    if name not in raw_cfg:
        raise ValueError(f"Missing required config section: {name!r}")
    return _require_mapping(raw_cfg[name], name)


def _require_sections(
    raw_cfg: Mapping[str, Any],
    sections: tuple[str, ...],
) -> dict[str, Mapping[str, Any]]:
    resolved = {name: _require_section(raw_cfg, name) for name in sections}
    extra = sorted((k for k in raw_cfg if k not in sections), key=str)
    if extra:
        joined = ", ".join(repr(k) for k in extra)
        raise ValueError(f"Unexpected config section(s): {joined}")
    return resolved


def _require_keys(
    section: Mapping[str, Any],
    section_name: str,
    keys: tuple[str, ...],
) -> None:
    missing = [key for key in keys if key not in section]
    if missing:
        joined = ", ".join(f"{section_name}.{k}" for k in missing)
        raise ValueError(f"Missing required config key(s): {joined}")
    extra = sorted((k for k in section if k not in keys), key=str)
    if extra:
        joined = ", ".join(f"{section_name}.{k}" for k in extra)
        raise ValueError(f"Unexpected config key(s): {joined}")


def load_config(config_path: Path | str | None = None) -> PipelineConfig:
    """Load, validate, and freeze the pipeline configuration from YAML."""
    if config_path is None:
        project_root = find_project_root()
        resolved_config_path = project_root / "configs" / "pipeline.yaml"
    else:
        resolved_config_path = Path(config_path)
        try:
            project_root = find_project_root(resolved_config_path)
        except FileNotFoundError:
            project_root = find_project_root()

    if not resolved_config_path.exists():
        raise FileNotFoundError(
            f"Configuration file not found: {resolved_config_path}"
        )
    if not resolved_config_path.is_file():
        raise ValueError(
            f"Configuration path is not a file: {resolved_config_path}"
        )

    try:
        raw_text = resolved_config_path.read_text(encoding="utf-8")
        raw_cfg = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise ValueError(
            f"Malformed YAML in configuration file {resolved_config_path}: {exc}"
        ) from exc

    if not isinstance(raw_cfg, Mapping):
        raise ValueError(
            f"Top-level config in {resolved_config_path} must be a YAML mapping, "
            f"got {type(raw_cfg).__name__}"
        )

    sections = _require_sections(raw_cfg, _REQUIRED_SECTIONS)
    paths_sec = sections["paths"]
    data_sec = sections["data"]
    split_sec = sections["split"]
    models_sec = sections["models"]
    capacity_sec = sections["capacity"]

    _require_keys(paths_sec, "paths", _REQUIRED_PATHS_KEYS)
    _require_keys(data_sec, "data", _REQUIRED_DATA_KEYS)
    _require_keys(split_sec, "split", _REQUIRED_SPLIT_KEYS)
    _require_keys(models_sec, "models", _REQUIRED_MODELS_KEYS)
    _require_keys(capacity_sec, "capacity", _REQUIRED_CAPACITY_KEYS)

    ridge_sec = _require_mapping(models_sec["ridge"], "models.ridge")
    hgb_sec = _require_mapping(
        models_sec["hist_gradient_boosting"],
        "models.hist_gradient_boosting",
    )
    _require_keys(ridge_sec, "models.ridge", _REQUIRED_RIDGE_KEYS)
    _require_keys(
        hgb_sec, "models.hist_gradient_boosting", _REQUIRED_HGB_KEYS
    )

    scenarios_sec = _require_mapping(
        capacity_sec["scenarios"], "capacity.scenarios"
    )
    _require_keys(scenarios_sec, "capacity.scenarios", _REQUIRED_SCENARIO_NAMES)
    scenarios_map: dict[str, ScenarioConfig] = {}
    for name in _REQUIRED_SCENARIO_NAMES:
        sc_sec = _require_mapping(
            scenarios_sec[name], f"capacity.scenarios.{name}"
        )
        _require_keys(
            sc_sec, f"capacity.scenarios.{name}", _REQUIRED_SCENARIO_KEYS
        )
        scenarios_map[name] = ScenarioConfig(
            demand_multiplier=sc_sec["demand_multiplier"],
            rentals_per_unit=sc_sec["rentals_per_unit"],
        )

    raw_day_str = _validate_non_empty_str(
        paths_sec["raw_day_csv"], "paths.raw_day_csv"
    )
    raw_day_path = _normalize_path(raw_day_str, "paths.raw_day_csv")
    if not raw_day_path.is_absolute():
        raw_day_path = (project_root / raw_day_path).resolve()

    paths_cfg = PathsConfig(raw_day_csv=raw_day_path)
    data_cfg = DataContractConfig(
        date_column=data_sec["date_column"],
        date_format=data_sec["date_format"],
        drop_columns=data_sec["drop_columns"],
        target_column=data_sec["target_column"],
        count_columns=data_sec["count_columns"],
        continuous_columns=data_sec["continuous_columns"],
        categorical_domains=data_sec["categorical_domains"],
        ordered_categorical_domains=data_sec["ordered_categorical_domains"],
    )
    split_cfg = SplitConfig(
        train_ratio=split_sec["train_ratio"],
        val_ratio=split_sec["val_ratio"],
        test_ratio=split_sec["test_ratio"],
        rounding_strategy=split_sec["rounding_strategy"],
    )
    ridge_cfg = RidgeConfig(alpha=ridge_sec["alpha"])
    hgb_cfg = HistGradientBoostingConfig(
        max_iter=hgb_sec["max_iter"],
        learning_rate=hgb_sec["learning_rate"],
        max_depth=hgb_sec["max_depth"],
        min_samples_leaf=hgb_sec["min_samples_leaf"],
        l2_regularization=hgb_sec["l2_regularization"],
    )
    models_cfg = ModelsConfig(
        random_state=models_sec["random_state"],
        calendar_features=models_sec["calendar_features"],
        lag_steps=models_sec["lag_steps"],
        ridge=ridge_cfg,
        hist_gradient_boosting=hgb_cfg,
    )
    capacity_cfg = CapacityConfig(
        scenarios=scenarios_map,
        rounding_rule=capacity_sec["rounding_rule"],
        negative_forecast_policy=capacity_sec["negative_forecast_policy"],
        min_units=capacity_sec["min_units"],
        sensitivity_rentals_per_unit=capacity_sec["sensitivity_rentals_per_unit"],
    )

    return PipelineConfig(
        paths=paths_cfg,
        data=data_cfg,
        split=split_cfg,
        models=models_cfg,
        project_root=project_root,
        capacity=capacity_cfg,
    )

