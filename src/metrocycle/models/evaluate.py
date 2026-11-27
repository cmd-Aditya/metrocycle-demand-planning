"""Forecast evaluation metrics for MetroCycle."""

from __future__ import annotations

import numpy as np
import pandas as pd

__all__ = ["evaluate_forecast"]


def _to_finite_float64_array(series: pd.Series, name: str) -> np.ndarray:
    """Validate a non-empty real numeric Series and return finite float64 values."""
    if not isinstance(series, pd.Series):
        raise TypeError(f"{name} must be a pd.Series, got {type(series).__name__}")
    if series.empty:
        raise ValueError(f"{name} must not be empty")

    dtype = series.dtype
    if pd.api.types.is_bool_dtype(dtype):
        raise ValueError(f"{name} must be numeric, got boolean dtype {dtype}")
    if pd.api.types.is_complex_dtype(dtype):
        raise ValueError(
            f"{name} must be real-valued numeric, got complex dtype {dtype}"
        )
    if not pd.api.types.is_numeric_dtype(dtype):
        raise ValueError(f"{name} must be numeric, got {dtype}")

    if series.isna().any():
        raise ValueError(f"{name} must not contain null or NaN values")

    arr = series.to_numpy(dtype=np.float64)
    if not np.isfinite(arr).all():
        raise ValueError(
            f"{name} must contain only finite values (no inf or -inf)"
        )
    return arr


def evaluate_forecast(y_true: pd.Series, y_pred: pd.Series) -> dict[str, float]:
    """Compute MAE, RMSE, and ratio WAPE for aligned forecast series."""
    if not isinstance(y_true, pd.Series):
        raise TypeError(f"y_true must be a pd.Series, got {type(y_true).__name__}")
    if not isinstance(y_pred, pd.Series):
        raise TypeError(f"y_pred must be a pd.Series, got {type(y_pred).__name__}")

    true_arr = _to_finite_float64_array(y_true, "y_true")
    pred_arr = _to_finite_float64_array(y_pred, "y_pred")

    if len(y_true) != len(y_pred):
        raise ValueError(
            f"y_true and y_pred must have equal length, "
            f"got {len(y_true)} and {len(y_pred)}"
        )
    if not y_true.index.equals(y_pred.index):
        raise ValueError("y_true and y_pred must have identical aligned indices")

    abs_true_sum = float(np.sum(np.abs(true_arr)))
    if abs_true_sum == 0.0:
        raise ValueError("sum(abs(y_true)) must be non-zero to compute WAPE")

    errors = true_arr - pred_arr
    abs_errors = np.abs(errors)
    return {
        "mae": float(np.mean(abs_errors)),
        "rmse": float(np.sqrt(np.mean(errors**2))),
        "wape": float(np.sum(abs_errors) / abs_true_sum),
    }
