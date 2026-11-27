"""Typed configuration loader and data contract definitions for MetroCycle."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

import yaml

__all__ = [
    "DataContractConfig",
    "PathsConfig",
    "PipelineConfig",
    "SplitConfig",
    "find_project_root",
    "load_config",
]

_REQUIRED_SECTIONS = ("paths", "data", "split")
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


def _validate_non_empty_str(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field_name} must be a non-empty string, got {value!r}")
    return value


def _find_duplicates(values: Iterable[Any]) -> list[Any]:
    seen: set[Any] = set()
    duplicates: set[Any] = set()
    for value in values:
        if value in seen:
            duplicates.add(value)
        else:
            seen.add(value)
    return sorted(duplicates)


def _normalize_str_tuple(
    values: object,
    field_name: str,
    *,
    allow_empty: bool = False,
) -> tuple[str, ...]:
    if not isinstance(values, (tuple, list)):
        raise ValueError(
            f"{field_name} must be a sequence of strings, got {type(values).__name__}"
        )
    normalized = tuple(
        _validate_non_empty_str(item, f"{field_name}[{idx}]")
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
class PipelineConfig:
    """Top-level immutable configuration for the MetroCycle pipeline."""

    paths: PathsConfig
    data: DataContractConfig
    split: SplitConfig
    project_root: Path

    def __post_init__(self) -> None:
        if not isinstance(self.paths, PathsConfig):
            raise ValueError("paths must be a PathsConfig instance")
        if not isinstance(self.data, DataContractConfig):
            raise ValueError("data must be a DataContractConfig instance")
        if not isinstance(self.split, SplitConfig):
            raise ValueError("split must be a SplitConfig instance")
        object.__setattr__(
            self,
            "project_root",
            _normalize_path(self.project_root, "project_root"),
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


def _require_section(raw_cfg: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    if name not in raw_cfg:
        raise ValueError(f"Missing required config section: {name!r}")
    section = raw_cfg[name]
    if not isinstance(section, Mapping):
        raise ValueError(
            f"Config section {name!r} must be a mapping, got {type(section).__name__}"
        )
    return section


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

    _require_keys(paths_sec, "paths", _REQUIRED_PATHS_KEYS)
    _require_keys(data_sec, "data", _REQUIRED_DATA_KEYS)
    _require_keys(split_sec, "split", _REQUIRED_SPLIT_KEYS)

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

    return PipelineConfig(
        paths=paths_cfg,
        data=data_cfg,
        split=split_cfg,
        project_root=project_root,
    )

