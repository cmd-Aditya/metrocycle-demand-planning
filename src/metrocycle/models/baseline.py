"""Leakage-free baseline demand forecasters for MetroCycle."""

from __future__ import annotations

import numbers

import numpy as np
import pandas as pd

from metrocycle.models.evaluate import _to_finite_float64_array

__all__ = [
    "moving_average_7",
    "seasonal_naive",
]


def _build_future_index(train_index: pd.Index, horizon: int) -> pd.Index:
    """Build the contiguous future index continuing ``train_index``."""
    if isinstance(train_index, pd.RangeIndex):
        if train_index.step != 1:
            raise ValueError(
                "train.index RangeIndex must have step=1, "
                f"got step={train_index.step}"
            )
        start = int(train_index[-1]) + 1
        return pd.RangeIndex(start=start, stop=start + horizon, step=1)

    if isinstance(train_index, pd.DatetimeIndex):
        if train_index.tz is not None:
            raise ValueError("train.index DatetimeIndex must be timezone-naive")
        if train_index.isna().any():
            raise ValueError(
                "train.index DatetimeIndex must not contain null values"
            )
        diffs = train_index.diff()[1:]
        if not (diffs == pd.Timedelta(days=1)).all():
            raise ValueError(
                "train.index DatetimeIndex must be contiguous with 1-day spacing"
            )
        return pd.date_range(
            start=train_index[-1] + pd.Timedelta(days=1),
            periods=horizon,
            freq="D",
        ).as_unit("ns")

    if (
        not isinstance(train_index, pd.MultiIndex)
        and pd.api.types.is_integer_dtype(train_index.dtype)
        and not pd.api.types.is_bool_dtype(train_index.dtype)
    ):
        if train_index.isna().any():
            raise ValueError("train.index must not contain null values")
        diffs = train_index.to_series().diff().iloc[1:]
        if not (diffs == 1).all():
            raise ValueError(
                "train.index integer Index must be monotonically increasing "
                "with step=1"
            )
        start = int(train_index[-1]) + 1
        return pd.RangeIndex(start=start, stop=start + horizon, step=1)

    raise ValueError(
        "train.index must be a contiguous 1-step integer index or a "
        f"contiguous daily DatetimeIndex, got {type(train_index).__name__} "
        f"with dtype {train_index.dtype}"
    )


def _prepare_baseline_series(
    train: pd.DataFrame,
    horizon: int | numbers.Integral,
) -> tuple[pd.Series, pd.Index, int]:
    """Validate baseline frame and horizon, returning (cnt, future_index, horizon)."""
    if not isinstance(train, pd.DataFrame):
        raise TypeError(f"train must be a pd.DataFrame, got {type(train).__name__}")
    if (
        isinstance(horizon, (bool, np.bool_))
        or not isinstance(horizon, numbers.Integral)
        or int(horizon) < 1
    ):
        raise ValueError(
            "horizon must be an integer >= 1 (not bool), "
            f"got {type(horizon).__name__}: {horizon!r}"
        )
    horizon_int = int(horizon)
    if train.columns.duplicated().any():
        raise ValueError("train must not contain duplicate column names")

    missing_cols = [col for col in ("dteday", "cnt") if col not in train.columns]
    if missing_cols:
        raise ValueError(f"train is missing required column(s): {missing_cols}")
    if len(train) < 7:
        raise ValueError(
            "train must contain at least 7 rows for weekly baselines, "
            f"got {len(train)}"
        )

    dteday = train["dteday"]
    if isinstance(dteday.dtype, pd.DatetimeTZDtype) or (
        not pd.api.types.is_datetime64_any_dtype(dteday.dtype)
    ):
        raise ValueError(
            "Column 'dteday' must have timezone-naive datetime64 dtype, "
            f"got {dteday.dtype}"
        )
    if dteday.isna().any():
        raise ValueError("Column 'dteday' must not contain null values")
    diffs = dteday.diff().iloc[1:]
    if (diffs <= pd.Timedelta(0)).any():
        raise ValueError(
            "Column 'dteday' must be strictly increasing "
            "(no unsorted or duplicate dates)"
        )
    if (diffs != pd.Timedelta(days=1)).any():
        raise ValueError(
            "Column 'dteday' must have contiguous 1-day spacing "
            "(no calendar gaps)"
        )

    cnt_arr = _to_finite_float64_array(train["cnt"], "Column 'cnt'")
    if (cnt_arr < 0.0).any():
        raise ValueError("Column 'cnt' must be non-negative (>= 0)")

    cnt = pd.Series(cnt_arr, index=train.index, dtype="float64", name="cnt")
    future_index = _build_future_index(train.index, horizon_int)
    return cnt, future_index, horizon_int


def seasonal_naive(
    train: pd.DataFrame,
    horizon: int | numbers.Integral,
) -> pd.Series:
    """Forecast ``horizon`` future days by repeating the last 7 daily observations."""
    cnt, future_index, horizon_int = _prepare_baseline_series(train, horizon)
    last_7 = cnt.iloc[-7:].to_numpy(dtype=np.float64)
    preds = last_7[np.arange(horizon_int) % 7]
    return pd.Series(
        preds,
        index=future_index,
        dtype="float64",
        name="seasonal_naive",
    )


def moving_average_7(
    train: pd.DataFrame,
    horizon: int | numbers.Integral,
) -> pd.Series:
    """Forecast ``horizon`` future days as the mean of the last 7 days."""
    cnt, future_index, horizon_int = _prepare_baseline_series(train, horizon)
    level = float(np.mean(cnt.iloc[-7:].to_numpy(dtype=np.float64)))
    preds = np.full(horizon_int, level, dtype=np.float64)
    return pd.Series(
        preds,
        index=future_index,
        dtype="float64",
        name="moving_average_7",
    )
