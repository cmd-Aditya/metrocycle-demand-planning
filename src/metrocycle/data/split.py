"""Leakage-free chronological train/validation/test splitting for MetroCycle."""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from metrocycle.config import (
    DataContractConfig,
    PipelineConfig,
    SplitConfig,
    load_config,
)
from metrocycle.data.audit import build_day_schema, validate_day_data

__all__ = [
    "SplitResult",
    "chronological_split",
    "compute_split_sizes",
]


def _validate_datetime_series(series: pd.Series, label: str) -> None:
    """Validate that ``series`` has timezone-naive datetime64 dtype and no nulls."""
    if isinstance(series.dtype, pd.DatetimeTZDtype) or (
        not pd.api.types.is_datetime64_any_dtype(series.dtype)
    ):
        raise ValueError(
            f"{label} must have timezone-naive datetime64 dtype, got {series.dtype}"
        )
    if series.isna().any():
        raise ValueError(f"{label} must not contain null values")


@dataclass(frozen=True)
class SplitResult:
    """Immutable container for chronological train, validation, and test splits."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame

    def summary(self, date_column: str = "dteday") -> pd.DataFrame:
        """Return an in-memory summary DataFrame of split bounds and dates."""
        if not isinstance(date_column, str) or not date_column.strip():
            raise ValueError(
                f"date_column must be a non-empty string, got {date_column!r}"
            )

        rows: list[dict[str, object]] = []
        offset = 0
        for split_name, part in (
            ("train", self.train),
            ("val", self.val),
            ("test", self.test),
        ):
            if not isinstance(part, pd.DataFrame):
                raise TypeError(
                    f"Split {split_name!r} must be a pd.DataFrame, "
                    f"got {type(part).__name__}"
                )
            if part.empty:
                raise ValueError(f"Split {split_name!r} must not be empty")
            if date_column not in part.columns:
                raise ValueError(
                    f"Column {date_column!r} not found in split {split_name!r}"
                )
            _validate_datetime_series(
                part[date_column],
                f"Column {date_column!r} in split {split_name!r}",
            )
            dates = part[date_column]

            n_days = len(part)
            rows.append(
                {
                    "split": split_name,
                    "n_days": n_days,
                    "start_date": pd.Timestamp(dates.min()),
                    "end_date": pd.Timestamp(dates.max()),
                    "row_start": offset,
                    "row_end": offset + n_days - 1,
                }
            )
            offset += n_days

        summary_df = pd.DataFrame(
            rows,
            columns=[
                "split",
                "n_days",
                "start_date",
                "end_date",
                "row_start",
                "row_end",
            ],
        )
        for col in ("n_days", "row_start", "row_end"):
            summary_df[col] = summary_df[col].astype("int64")
        for col in ("start_date", "end_date"):
            summary_df[col] = pd.to_datetime(summary_df[col]).dt.as_unit("ns")
        return summary_df


def compute_split_sizes(
    n_rows: int,
    split_cfg: SplitConfig,
) -> tuple[int, int, int]:
    """Compute (train, val, test) partition sizes using cumulative rounding."""
    if isinstance(n_rows, bool) or not isinstance(n_rows, int):
        raise ValueError(
            "n_rows must be an integer (not bool), "
            f"got {type(n_rows).__name__}: {n_rows!r}"
        )
    if n_rows < 3:
        raise ValueError(
            "n_rows must be at least 3 to form non-empty train, val, and test splits; "
            f"got n_rows={n_rows}"
        )
    if not isinstance(split_cfg, SplitConfig):
        raise ValueError(
            f"split_cfg must be a SplitConfig instance, got {type(split_cfg).__name__}"
        )
    if split_cfg.rounding_strategy != "cumulative":
        raise ValueError(
            f"Unsupported split rounding_strategy {split_cfg.rounding_strategy!r}; "
            "expected 'cumulative'"
        )

    train_end = int(round(n_rows * split_cfg.train_ratio))
    val_end = int(round(n_rows * (split_cfg.train_ratio + split_cfg.val_ratio)))
    n_train = train_end
    n_val = val_end - train_end
    n_test = n_rows - val_end

    if n_train <= 0 or n_val <= 0 or n_test <= 0:
        raise ValueError(
            f"Split sizes must all be positive for n_rows={n_rows} with ratios "
            f"({split_cfg.train_ratio}, {split_cfg.val_ratio}, {split_cfg.test_ratio}); "
            f"got (train={n_train}, val={n_val}, test={n_test})"
        )

    return (n_train, n_val, n_test)


def _validate_temporal_index(df: pd.DataFrame, date_column: str) -> None:
    """Validate date column presence, dtype, nulls, ordering, and 1-day spacing."""
    if date_column not in df.columns:
        raise ValueError(
            f"Date column {date_column!r} not found in DataFrame columns "
            f"{list(df.columns)}"
        )

    date_series = df[date_column]
    _validate_datetime_series(date_series, f"Date column {date_column!r}")

    if len(date_series) > 1:
        diffs = date_series.diff().iloc[1:]
        if (diffs <= pd.Timedelta(0)).any():
            raise ValueError(
                f"Date column {date_column!r} must be strictly increasing "
                "(no unsorted or duplicate dates)"
            )
        if (diffs != pd.Timedelta(days=1)).any():
            raise ValueError(
                f"Date column {date_column!r} must have contiguous 1-day step "
                "(no calendar gaps)"
            )


def _resolve_split_and_data_config(
    config: PipelineConfig | SplitConfig | None,
) -> tuple[SplitConfig, DataContractConfig | None]:
    """Resolve split and optional data contract config from supported inputs."""
    if config is None:
        cfg = load_config()
        return cfg.split, cfg.data
    if isinstance(config, PipelineConfig):
        return config.split, config.data
    if isinstance(config, SplitConfig):
        return config, None
    raise ValueError(
        "config must be PipelineConfig, SplitConfig, or None; "
        f"got {type(config).__name__}"
    )


def chronological_split(
    df: pd.DataFrame,
    config: PipelineConfig | SplitConfig | None = None,
    validate_input: bool = True,
) -> SplitResult:
    """Split a daily dataset chronologically into train, val, and test frames."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"expected pd.DataFrame, got {type(df).__name__}")
    if not isinstance(validate_input, bool):
        raise ValueError(
            f"validate_input must be a bool, got {type(validate_input).__name__}"
        )

    split_cfg, data_cfg = _resolve_split_and_data_config(config)
    date_col = "dteday" if data_cfg is None else data_cfg.date_column

    if validate_input:
        schema = build_day_schema(data_cfg) if data_cfg is not None else None
        validated_df = validate_day_data(df, schema=schema)
    else:
        _validate_temporal_index(df, date_col)
        validated_df = df

    n_train, n_val, n_test = compute_split_sizes(len(validated_df), split_cfg)

    train = validated_df.iloc[:n_train].copy()
    val = validated_df.iloc[n_train : n_train + n_val].copy()
    test = validated_df.iloc[n_train + n_val :].copy()

    if train.empty or val.empty or test.empty:
        raise ValueError(
            "Post-split invariant violated: all split partitions must be non-empty"
        )
    if len(train) + len(val) + len(test) != len(validated_df):
        raise ValueError(
            "Post-split invariant violated: partition row counts "
            f"({len(train)} + {len(val)} + {len(test)}) do not sum to "
            f"{len(validated_df)}"
        )

    train_max = train[date_col].max()
    val_min = val[date_col].min()
    val_max = val[date_col].max()
    test_min = test[date_col].min()

    if not (train_max < val_min and val_max < test_min):
        raise ValueError(
            "Post-split invariant violated: splits are not strictly ordered in time"
        )
    if train_max + pd.Timedelta(days=1) != val_min:
        raise ValueError(
            "Post-split invariant violated: gap or overlap at train/val seam "
            f"({train_max} -> {val_min})"
        )
    if val_max + pd.Timedelta(days=1) != test_min:
        raise ValueError(
            "Post-split invariant violated: gap or overlap at val/test seam "
            f"({val_max} -> {test_min})"
        )

    train_dates = set(train[date_col])
    val_dates = set(val[date_col])
    test_dates = set(test[date_col])
    if (
        (train_dates & val_dates)
        or (val_dates & test_dates)
        or (train_dates & test_dates)
    ):
        raise ValueError(
            "Post-split invariant violated: date intersections between splits "
            "must be empty"
        )

    return SplitResult(train=train, val=val, test=test)
