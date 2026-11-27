"""Contract tests for forecast evaluation metrics."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from metrocycle.models import evaluate_forecast


def test_evaluate_forecast_perfect_prediction() -> None:
    y_true = pd.Series([100.0, 250.0, 400.0], index=[0, 1, 2])
    y_pred = pd.Series([100.0, 250.0, 400.0], index=[0, 1, 2])

    metrics = evaluate_forecast(y_true, y_pred)

    assert set(metrics.keys()) == {"mae", "rmse", "wape"}
    for value in metrics.values():
        assert type(value) is float
        assert value == 0.0


def test_evaluate_forecast_hand_computed_values() -> None:
    y_true = pd.Series([300.0, 500.0], index=[10, 11])
    y_pred = pd.Series([315.0, 395.0], index=[10, 11])

    metrics = evaluate_forecast(y_true, y_pred)

    assert set(metrics.keys()) == {"mae", "rmse", "wape"}
    for value in metrics.values():
        assert type(value) is float

    assert metrics["mae"] == pytest.approx(60.0)
    assert metrics["rmse"] == pytest.approx(75.0)
    assert metrics["wape"] == pytest.approx(0.15)
    assert metrics["wape"] != pytest.approx(15.0)

    int_metrics = evaluate_forecast(
        pd.Series([300, 500], dtype="int64"),
        pd.Series([315, 395], dtype="int64"),
    )
    assert all(type(v) is float for v in int_metrics.values())
    assert int_metrics["mae"] == pytest.approx(60.0)
    assert int_metrics["rmse"] == pytest.approx(75.0)
    assert int_metrics["wape"] == pytest.approx(0.15)


def test_evaluate_forecast_zero_sum_guard_and_signed_cancellation() -> None:
    # Signed errors (+50, -50) must NOT cancel in numerator.
    metrics_signed_err = evaluate_forecast(
        pd.Series([200.0, 300.0]),
        pd.Series([150.0, 350.0]),
    )
    assert metrics_signed_err["mae"] == pytest.approx(50.0)
    assert metrics_signed_err["rmse"] == pytest.approx(50.0)
    assert metrics_signed_err["wape"] == pytest.approx(0.2)
    assert metrics_signed_err["wape"] > 0.0

    # Cancelling signed y_true ([-50, +50]) uses sum(abs(y_true)) == 100.0.
    metrics_signed_true = evaluate_forecast(
        pd.Series([-50.0, 50.0]),
        pd.Series([-40.0, 40.0]),
    )
    assert metrics_signed_true["mae"] == pytest.approx(10.0)
    assert metrics_signed_true["rmse"] == pytest.approx(10.0)
    assert metrics_signed_true["wape"] == pytest.approx(0.2)

    with pytest.raises(
        ValueError,
        match=r"sum\(abs\(y_true\)\) must be non-zero to compute WAPE",
    ):
        evaluate_forecast(
            pd.Series([0.0, 0.0]),
            pd.Series([1.0, 2.0]),
        )

    with pytest.raises(
        ValueError,
        match=r"sum\(abs\(y_true\)\) must be non-zero to compute WAPE",
    ):
        evaluate_forecast(
            pd.Series([0.0, 0.0]),
            pd.Series([0.0, 0.0]),
        )


def test_evaluate_forecast_rejects_length_and_index_mismatch() -> None:
    with pytest.raises(ValueError, match=r"y_true must not be empty"):
        evaluate_forecast(
            pd.Series([], dtype="float64"),
            pd.Series([], dtype="float64"),
        )

    with pytest.raises(ValueError, match=r"y_pred must not be empty"):
        evaluate_forecast(
            pd.Series([1.0, 2.0]),
            pd.Series([], dtype="float64"),
        )

    with pytest.raises(ValueError, match=r"equal length"):
        evaluate_forecast(
            pd.Series([1.0, 2.0, 3.0]),
            pd.Series([1.0, 2.0]),
        )

    with pytest.raises(ValueError, match=r"identical aligned indices"):
        evaluate_forecast(
            pd.Series([1.0, 2.0], index=[0, 1]),
            pd.Series([1.0, 2.0], index=[1, 2]),
        )

    with pytest.raises(ValueError, match=r"identical aligned indices"):
        evaluate_forecast(
            pd.Series([1.0, 2.0], index=[0, 1]),
            pd.Series([1.0, 2.0], index=[1, 0]),
        )


def test_evaluate_forecast_rejects_nan_inf_and_invalid_dtypes() -> None:
    valid = pd.Series([10.0, 20.0])

    for bad_val in (np.nan, np.inf, -np.inf):
        bad_series = pd.Series([10.0, bad_val])
        with pytest.raises(
            ValueError,
            match=r"(must not contain null or NaN|must contain only finite values)",
        ):
            evaluate_forecast(bad_series, valid)
        with pytest.raises(
            ValueError,
            match=r"(must not contain null or NaN|must contain only finite values)",
        ):
            evaluate_forecast(valid, bad_series)

    nullable_na = pd.Series([10, pd.NA], dtype="Int64")
    with pytest.raises(ValueError, match=r"must not contain null or NaN"):
        evaluate_forecast(nullable_na, valid)

    invalid_dtype_series = [
        pd.Series([True, False]),
        pd.Series([True, False], dtype="boolean"),
        pd.Series(["10", "20"]),
        pd.Series(["10", "20"], dtype=object),
        pd.Series([10.0, "20"], dtype=object),
        pd.Series(pd.date_range("2020-01-01", periods=2)),
        pd.Series(pd.Categorical([10, 20])),
        pd.Series([10 + 0j, 20 + 0j]),
    ]
    for bad_series in invalid_dtype_series:
        with pytest.raises(
            ValueError,
            match=r"(must be numeric|must be real-valued numeric|must contain only real numeric)",
        ):
            evaluate_forecast(bad_series, valid)
        with pytest.raises(
            ValueError,
            match=r"(must be numeric|must be real-valued numeric|must contain only real numeric)",
        ):
            evaluate_forecast(valid, bad_series)

    for non_series in ([10.0, 20.0], np.array([10.0, 20.0]), pd.DataFrame({"a": [10.0, 20.0]})):
        with pytest.raises(TypeError, match=r"y_true must be a pd\.Series"):
            evaluate_forecast(non_series, valid)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match=r"y_pred must be a pd\.Series"):
            evaluate_forecast(valid, non_series)  # type: ignore[arg-type]
