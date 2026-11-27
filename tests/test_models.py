"""Contract and leakage-proof tests for MetroCycle baseline and learned models."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd
import pytest
import yaml

from metrocycle.config import (
    ModelsConfig,
    PipelineConfig,
    find_project_root,
    load_config,
)
from metrocycle.data import SplitResult, chronological_split, load_and_audit_day
from metrocycle.models import (
    LearnedForecaster,
    evaluate_forecast,
    fit_hist_gradient_boosting,
    fit_ridge,
    moving_average_7,
    seasonal_naive,
)
from metrocycle.models.learned import build_lag_calendar_features


def _make_daily_frame(
    counts: list[int] | np.ndarray,
    *,
    start: str = "2011-01-01",
    index: pd.Index | None = None,
) -> pd.DataFrame:
    """Build a minimal daily DataFrame with exact MetroCycle categorical contracts."""
    n = len(counts)
    dates = pd.date_range(start, periods=n, freq="D").as_unit("ns")
    weekday_vals = (dates.dayofweek.to_numpy(dtype=np.int64) + 1) % 7
    mnth_vals = dates.month.to_numpy(dtype=np.int64)
    holiday_vals = np.zeros(n, dtype=np.int64)
    workingday_vals = np.where(np.isin(weekday_vals, [0, 6]), 0, 1).astype(np.int64)

    df = pd.DataFrame(
        {
            "dteday": pd.Series(dates, dtype="datetime64[ns]"),
            "weekday": pd.Series(
                pd.Categorical(
                    weekday_vals,
                    dtype=pd.CategoricalDtype(
                        categories=pd.Index(range(7), dtype="int64"),
                        ordered=False,
                    ),
                )
            ),
            "mnth": pd.Series(
                pd.Categorical(
                    mnth_vals,
                    dtype=pd.CategoricalDtype(
                        categories=pd.Index(range(1, 13), dtype="int64"),
                        ordered=False,
                    ),
                )
            ),
            "holiday": pd.Series(
                pd.Categorical(
                    holiday_vals,
                    dtype=pd.CategoricalDtype(
                        categories=pd.Index([0, 1], dtype="int64"),
                        ordered=False,
                    ),
                )
            ),
            "workingday": pd.Series(
                pd.Categorical(
                    workingday_vals,
                    dtype=pd.CategoricalDtype(
                        categories=pd.Index([0, 1], dtype="int64"),
                        ordered=False,
                    ),
                )
            ),
            "cnt": pd.Series(counts, dtype="int64"),
        }
    )
    if index is not None:
        df.index = index
    return df


def _write_custom_yaml(
    tmp_path: Path,
    filename: str,
    mutate_fn: object,
) -> Path:
    base_yaml = find_project_root() / "configs" / "pipeline.yaml"
    raw_cfg = yaml.safe_load(base_yaml.read_text(encoding="utf-8"))
    mutate_fn(raw_cfg)  # type: ignore[operator]
    out_path = tmp_path / filename
    out_path.write_text(yaml.safe_dump(raw_cfg, sort_keys=False), encoding="utf-8")
    return out_path


@pytest.fixture(scope="module")
def real_config() -> PipelineConfig:
    """Return the validated repository PipelineConfig."""
    return load_config()


@pytest.fixture(scope="module")
def real_split(real_config: PipelineConfig) -> SplitResult:
    """Return the audited and chronologically split MetroCycle dataset."""
    df = load_and_audit_day(real_config)
    return chronological_split(df, real_config)


def test_config_loads_and_validates_models_section(tmp_path: Path) -> None:
    cfg = load_config()
    assert isinstance(cfg.models, ModelsConfig)
    assert cfg.models.random_state == 42
    assert cfg.models.calendar_features == (
        "weekday",
        "mnth",
        "holiday",
        "workingday",
    )
    assert cfg.models.lag_steps == (1, 7, 14)
    assert cfg.models.ridge.alpha == 1.0
    assert cfg.models.hist_gradient_boosting.max_iter == 100
    assert cfg.models.hist_gradient_boosting.learning_rate == 0.1
    assert cfg.models.hist_gradient_boosting.max_depth is None
    assert cfg.models.hist_gradient_boosting.min_samples_leaf == 20
    assert cfg.models.hist_gradient_boosting.l2_regularization == 0.0

    # Valid ordered categorical column in calendar_features works.
    ordered_cal_path = _write_custom_yaml(
        tmp_path,
        "ordered_cal.yaml",
        lambda raw: raw["models"]["calendar_features"].append("weathersit"),
    )
    ordered_cfg = load_config(ordered_cal_path)
    assert "weathersit" in ordered_cfg.models.calendar_features

    missing_models_path = _write_custom_yaml(
        tmp_path,
        "missing_models.yaml",
        lambda raw: raw.pop("models"),
    )
    with pytest.raises(
        ValueError,
        match=r"Missing required config section: 'models'",
    ):
        load_config(missing_models_path)

    invalid_cases: list[tuple[str, object, str]] = [
        (
            "zero_alpha.yaml",
            lambda raw: raw["models"]["ridge"].__setitem__("alpha", 0.0),
            r"models\.ridge\.alpha must be > 0\.0",
        ),
        (
            "neg_alpha.yaml",
            lambda raw: raw["models"]["ridge"].__setitem__("alpha", -0.5),
            r"models\.ridge\.alpha must be > 0\.0",
        ),
        (
            "bool_alpha.yaml",
            lambda raw: raw["models"]["ridge"].__setitem__("alpha", True),
            r"models\.ridge\.alpha must be a finite number",
        ),
        (
            "empty_lags.yaml",
            lambda raw: raw["models"].__setitem__("lag_steps", []),
            r"models\.lag_steps must not be empty",
        ),
        (
            "zero_lag.yaml",
            lambda raw: raw["models"].__setitem__("lag_steps", [0, 7]),
            r"models\.lag_steps\[0\] must be >= 1",
        ),
        (
            "dup_lag.yaml",
            lambda raw: raw["models"].__setitem__("lag_steps", [1, 7, 7]),
            r"models\.lag_steps must not contain duplicate",
        ),
        (
            "bool_lag.yaml",
            lambda raw: raw["models"].__setitem__("lag_steps", [True]),
            r"models\.lag_steps\[0\] must be an integer \(not bool\)",
        ),
        (
            "cal_overlap_target.yaml",
            lambda raw: raw["models"].__setitem__("calendar_features", ["cnt"]),
            r"models\.calendar_features must not overlap",
        ),
        (
            "cal_overlap_temp.yaml",
            lambda raw: raw["models"].__setitem__("calendar_features", ["temp"]),
            r"models\.calendar_features must not overlap",
        ),
        (
            "cal_unknown.yaml",
            lambda raw: raw["models"].__setitem__("calendar_features", ["unknown"]),
            r"unknown column\(s\): \['unknown'\]",
        ),
        (
            "cal_empty.yaml",
            lambda raw: raw["models"].__setitem__("calendar_features", []),
            r"models\.calendar_features must not be empty",
        ),
        (
            "hgb_max_iter.yaml",
            lambda raw: raw["models"]["hist_gradient_boosting"].__setitem__(
                "max_iter", 0
            ),
            r"models\.hist_gradient_boosting\.max_iter must be >= 1",
        ),
        (
            "hgb_lr.yaml",
            lambda raw: raw["models"]["hist_gradient_boosting"].__setitem__(
                "learning_rate", 0.0
            ),
            r"models\.hist_gradient_boosting\.learning_rate must be > 0\.0",
        ),
        (
            "hgb_depth.yaml",
            lambda raw: raw["models"]["hist_gradient_boosting"].__setitem__(
                "max_depth", 0
            ),
            r"models\.hist_gradient_boosting\.max_depth must be >= 1",
        ),
        (
            "hgb_min_leaf.yaml",
            lambda raw: raw["models"]["hist_gradient_boosting"].__setitem__(
                "min_samples_leaf", 0
            ),
            r"models\.hist_gradient_boosting\.min_samples_leaf must be >= 1",
        ),
        (
            "hgb_l2.yaml",
            lambda raw: raw["models"]["hist_gradient_boosting"].__setitem__(
                "l2_regularization", -0.1
            ),
            r"models\.hist_gradient_boosting\.l2_regularization must be >= 0\.0",
        ),
    ]

    for filename, mutator, pattern in invalid_cases:
        cfg_path = _write_custom_yaml(tmp_path, filename, mutator)
        with pytest.raises(ValueError, match=pattern):
            load_config(cfg_path)


def test_seasonal_naive_horizon_le_7_and_gt_7() -> None:
    counts = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100]
    train = _make_daily_frame(counts)
    expected_cycle = [40.0, 50.0, 60.0, 70.0, 80.0, 90.0, 100.0]

    pred_1 = seasonal_naive(train, horizon=1)
    pd.testing.assert_series_equal(
        pred_1,
        pd.Series(
            [40.0],
            index=pd.RangeIndex(10, 11),
            dtype="float64",
            name="seasonal_naive",
        ),
    )

    pred_7 = seasonal_naive(train, horizon=7)
    pd.testing.assert_series_equal(
        pred_7,
        pd.Series(
            expected_cycle,
            index=pd.RangeIndex(10, 17),
            dtype="float64",
            name="seasonal_naive",
        ),
    )

    pred_10 = seasonal_naive(train, horizon=10)
    pd.testing.assert_series_equal(
        pred_10,
        pd.Series(
            expected_cycle + [40.0, 50.0, 60.0],
            index=pd.RangeIndex(10, 20),
            dtype="float64",
            name="seasonal_naive",
        ),
    )

    dt_index = pd.date_range("2011-01-01", periods=10, freq="D").as_unit("ns")
    dt_train = _make_daily_frame(counts, index=dt_index)
    pred_14 = seasonal_naive(dt_train, horizon=14)
    expected_dt_index = pd.date_range("2011-01-11", periods=14, freq="D").as_unit(
        "ns"
    )
    pd.testing.assert_series_equal(
        pred_14,
        pd.Series(
            expected_cycle * 2,
            index=expected_dt_index,
            dtype="float64",
            name="seasonal_naive",
        ),
    )


def test_moving_average_7_hand_computed_values() -> None:
    counts = [5000, 6000, 7000, 8000, 9000, 100, 200, 300, 400, 500, 600, 700]
    train = _make_daily_frame(counts)

    pred_5 = moving_average_7(train, horizon=5)
    pd.testing.assert_series_equal(
        pred_5,
        pd.Series(
            [400.0] * 5,
            index=pd.RangeIndex(12, 17),
            dtype="float64",
            name="moving_average_7",
        ),
    )

    pred_14 = moving_average_7(train, horizon=14)
    pd.testing.assert_series_equal(
        pred_14,
        pd.Series(
            [400.0] * 14,
            index=pd.RangeIndex(12, 26),
            dtype="float64",
            name="moving_average_7",
        ),
    )


def test_baselines_reject_invalid_inputs_and_preserve_determinism() -> None:
    valid = _make_daily_frame([100, 200, 300, 400, 500, 600, 700, 800])
    snapshot = valid.copy(deep=True)

    for fn in (seasonal_naive, moving_average_7):
        p1 = fn(valid, 10)
        p2 = fn(valid, 10)
        pd.testing.assert_series_equal(p1, p2)
        pd.testing.assert_frame_equal(valid, snapshot)

        with pytest.raises(TypeError, match=r"train must be a pd\.DataFrame"):
            fn([1, 2, 3], 7)  # type: ignore[arg-type]

        for bad_h in (0, -2, True, False, 1.5, "7"):
            with pytest.raises(
                ValueError,
                match=r"horizon must be an integer >= 1 \(not bool\)",
            ):
                fn(valid, bad_h)  # type: ignore[arg-type]

        with pytest.raises(ValueError, match=r"at least 7 rows"):
            fn(valid.iloc[:6], 3)

        with pytest.raises(ValueError, match=r"missing required column\(s\)"):
            fn(valid.drop(columns=["cnt"]), 3)

        dup_df = pd.concat([valid, valid[["cnt"]]], axis=1)
        with pytest.raises(ValueError, match=r"duplicate column names"):
            fn(dup_df, 3)

        bad_date_tz = valid.copy()
        bad_date_tz["dteday"] = bad_date_tz["dteday"].dt.tz_localize("UTC")
        with pytest.raises(ValueError, match=r"timezone-naive datetime64"):
            fn(bad_date_tz, 3)

        bad_date_gap = valid.drop(index=3).reset_index(drop=True)
        with pytest.raises(ValueError, match=r"contiguous 1-day spacing"):
            fn(bad_date_gap, 3)

        bad_date_unsorted = valid.copy()
        bad_date_unsorted.loc[[1, 2], "dteday"] = bad_date_unsorted.loc[
            [2, 1], "dteday"
        ].to_numpy()
        with pytest.raises(ValueError, match=r"strictly increasing"):
            fn(bad_date_unsorted, 3)

        bad_cnt_neg = valid.copy()
        bad_cnt_neg.loc[0, "cnt"] = -1
        with pytest.raises(ValueError, match=r"must be non-negative"):
            fn(bad_cnt_neg, 3)

        bad_cnt_nan = valid.copy()
        bad_cnt_nan["cnt"] = bad_cnt_nan["cnt"].astype("float64")
        bad_cnt_nan.loc[0, "cnt"] = np.nan
        with pytest.raises(ValueError, match=r"must not contain null or NaN"):
            fn(bad_cnt_nan, 3)

        bad_index = valid.copy()
        bad_index.index = pd.RangeIndex(0, len(valid) * 2, 2)
        with pytest.raises(ValueError, match=r"RangeIndex must have step=1"):
            fn(bad_index, 3)


def test_baselines_integrate_with_chronological_split_and_evaluate(
    real_split: SplitResult,
) -> None:
    train_val = pd.concat([real_split.train, real_split.val])

    for fn in (seasonal_naive, moving_average_7):
        val_preds = fn(real_split.train, len(real_split.val))
        assert val_preds.index.equals(real_split.val.index)
        val_metrics = evaluate_forecast(real_split.val["cnt"], val_preds)
        assert set(val_metrics.keys()) == {"mae", "rmse", "wape"}
        assert all(np.isfinite(val) and val > 0.0 for val in val_metrics.values())
        assert val_metrics["rmse"] >= val_metrics["mae"]
        assert val_metrics["wape"] < 1.0

        test_preds = fn(train_val, len(real_split.test))
        assert test_preds.index.equals(real_split.test.index)
        test_metrics = evaluate_forecast(real_split.test["cnt"], test_preds)
        assert set(test_metrics.keys()) == {"mae", "rmse", "wape"}
        assert all(np.isfinite(val) and val > 0.0 for val in test_metrics.values())
        assert test_metrics["rmse"] >= test_metrics["mae"]
        assert test_metrics["wape"] < 1.0


def test_build_lag_calendar_features_warmup_drop_and_dtype_preservation(
    real_split: SplitResult,
) -> None:
    train = real_split.train
    val = real_split.val

    X_train, y_train = build_lag_calendar_features(train)
    assert len(X_train) == len(train) - 14
    assert len(y_train) == len(train) - 14
    assert X_train.index.equals(train.index[14:])
    assert y_train.index.equals(train.index[14:])
    assert list(X_train.columns) == [
        "weekday",
        "mnth",
        "holiday",
        "workingday",
        "lag_1",
        "lag_7",
        "lag_14",
    ]
    assert not X_train.isna().any().any()
    assert not y_train.isna().any()
    assert y_train.dtype == np.dtype("float64")

    for col in ("weekday", "mnth", "holiday", "workingday"):
        assert isinstance(X_train[col].dtype, pd.CategoricalDtype)
        assert X_train[col].dtype == train[col].dtype
        assert X_train[col].dtype.categories.dtype == np.dtype("int64")
        assert list(X_train[col].dtype.categories) == list(
            train[col].dtype.categories
        )
        assert bool(X_train[col].dtype.ordered) is False

    for lag_col in ("lag_1", "lag_7", "lag_14"):
        assert X_train[lag_col].dtype == np.dtype("float64")

    assert X_train.iloc[0]["lag_1"] == float(train["cnt"].iloc[13])
    assert X_train.iloc[0]["lag_7"] == float(train["cnt"].iloc[7])
    assert X_train.iloc[0]["lag_14"] == float(train["cnt"].iloc[0])
    assert y_train.iloc[0] == float(train["cnt"].iloc[14])

    X_val, y_val = build_lag_calendar_features(val, history_df=train)
    assert len(X_val) == len(val)
    assert len(y_val) == len(val)
    assert X_val.index.equals(val.index)
    assert y_val.index.equals(val.index)
    assert X_val.iloc[0]["lag_1"] == float(train["cnt"].iloc[-1])
    assert X_val.iloc[0]["lag_7"] == float(train["cnt"].iloc[-7])
    assert X_val.iloc[0]["lag_14"] == float(train["cnt"].iloc[-14])
    assert y_val.iloc[0] == float(val["cnt"].iloc[0])

    X_one, y_one = build_lag_calendar_features(
        val.iloc[:1], history_df=train.iloc[-14:]
    )
    assert len(X_one) == 1
    assert X_one.index.equals(val.iloc[:1].index)
    assert y_one.iloc[0] == float(val["cnt"].iloc[0])

    with pytest.raises(ValueError, match=r"at least 15 rows"):
        build_lag_calendar_features(train.iloc[:14])

    with pytest.raises(ValueError, match=r"at least 14 rows"):
        build_lag_calendar_features(val, history_df=train.iloc[-13:])

    with pytest.raises(ValueError, match=r"contiguous 1-day seam"):
        build_lag_calendar_features(val.iloc[1:], history_df=train)

    with pytest.raises(ValueError, match=r"contiguous 1-day seam"):
        build_lag_calendar_features(train.iloc[-1:], history_df=train)

    gapped_target = val.drop(index=val.index[5])
    with pytest.raises(ValueError, match=r"contiguous 1-day spacing"):
        build_lag_calendar_features(gapped_target, history_df=train)

    neg_target = train.copy()
    neg_target.iloc[0, neg_target.columns.get_loc("cnt")] = -5
    with pytest.raises(ValueError, match=r"must be non-negative"):
        build_lag_calendar_features(neg_target)


def test_learned_models_fit_predict_shapes_and_reproducibility(
    real_config: PipelineConfig,
    real_split: SplitResult,
) -> None:
    train, val, test = real_split.train, real_split.val, real_split.test
    train_val = pd.concat([train, val])

    for fit_fn, expected_name in (
        (fit_ridge, "ridge"),
        (fit_hist_gradient_boosting, "hist_gradient_boosting"),
    ):
        model_a = fit_fn(train, real_config)
        model_b = fit_fn(train, real_config)
        model_default = fit_fn(train)
        model_models_cfg = fit_fn(train, real_config.models)

        assert isinstance(model_a, LearnedForecaster)
        assert model_a.name == expected_name
        assert isinstance(model_a.categorical_domains, MappingProxyType)
        with pytest.raises(TypeError, match=r"does not support item assignment"):
            model_a.categorical_domains["weekday"] = (0, 1)  # type: ignore[index]
        with pytest.raises(FrozenInstanceError, match=r"cannot assign to field"):
            model_a.name = "mutated"  # type: ignore[misc]

        pd.testing.assert_frame_equal(
            model_a.history_tail, train[["dteday", "cnt"]].iloc[-14:]
        )

        if expected_name == "hist_gradient_boosting":
            assert model_a.estimator.early_stopping is False
            assert model_a.estimator.random_state == real_config.models.random_state

        rec_val_a = model_a.predict_recursive(val)
        rec_val_b = model_b.predict_recursive(val)
        pd.testing.assert_series_equal(rec_val_a, rec_val_b)
        pd.testing.assert_series_equal(
            model_default.predict_recursive(val.iloc[:20]), rec_val_a.iloc[:20]
        )
        pd.testing.assert_series_equal(
            model_models_cfg.predict_recursive(val.iloc[:20]), rec_val_a.iloc[:20]
        )

        assert rec_val_a.shape == (len(val),)
        assert rec_val_a.index.equals(val.index)
        assert rec_val_a.dtype == np.dtype("float64")
        assert rec_val_a.name == expected_name
        assert np.isfinite(rec_val_a.to_numpy()).all()

        # predict_recursive must not require target or weather columns.
        calendar_only_val = val[
            ["dteday", "weekday", "mnth", "holiday", "workingday"]
        ].copy()
        rec_cal_only = model_a.predict_recursive(calendar_only_val)
        pd.testing.assert_series_equal(rec_cal_only, rec_val_a)

        one_step_val_a = model_a.predict_one_step(val)
        one_step_val_b = model_b.predict_one_step(val)
        pd.testing.assert_series_equal(one_step_val_a, one_step_val_b)
        pd.testing.assert_series_equal(
            model_default.predict_one_step(val), one_step_val_a
        )
        pd.testing.assert_series_equal(
            model_models_cfg.predict_one_step(val), one_step_val_a
        )
        assert one_step_val_a.shape == (len(val),)
        assert one_step_val_a.index.equals(val.index)
        assert one_step_val_a.dtype == np.dtype("float64")
        assert one_step_val_a.name == expected_name

        val_metrics = evaluate_forecast(val["cnt"], rec_val_a)
        assert all(np.isfinite(v) and v > 0.0 for v in val_metrics.values())

        rec_test = model_a.predict_recursive(test, history_df=train_val)
        one_step_test = model_a.predict_one_step(test, history_df=train_val)
        assert rec_test.shape == (len(test),)
        assert one_step_test.shape == (len(test),)
        assert rec_test.index.equals(test.index)
        assert one_step_test.index.equals(test.index)

        with pytest.raises(ValueError, match=r"contiguous 1-day seam"):
            model_a.predict_recursive(test)

    # Verify ordered categorical feature (weathersit) works end-to-end.
    ordered_cfg = PipelineConfig(
        paths=real_config.paths,
        data=real_config.data,
        split=real_config.split,
        models=ModelsConfig(
            random_state=real_config.models.random_state,
            calendar_features=("weekday", "weathersit"),
            lag_steps=(1, 7),
            ridge=real_config.models.ridge,
            hist_gradient_boosting=real_config.models.hist_gradient_boosting,
        ),
        project_root=real_config.project_root,
    )
    ridge_ord = fit_ridge(train, ordered_cfg)
    hgbr_ord = fit_hist_gradient_boosting(train, ordered_cfg)
    assert len(ridge_ord.predict_recursive(val.iloc[:20])) == 20
    assert len(hgbr_ord.predict_recursive(val.iloc[:20])) == 20
    assert len(hgbr_ord.predict_one_step(val)) == len(val)


def test_learned_models_reject_categorical_dtype_coercion(
    real_config: PipelineConfig,
    real_split: SplitResult,
) -> None:
    train, val = real_split.train, real_split.val
    ridge = fit_ridge(train, real_config)
    hgbr = fit_hist_gradient_boosting(train, real_config)

    def _corrupt_weekday(frame: pd.DataFrame, kind: str) -> pd.DataFrame:
        bad = frame.copy()
        if kind == "int64":
            bad["weekday"] = bad["weekday"].astype("int64")
        elif kind == "float64":
            bad["weekday"] = bad["weekday"].astype("float64")
        elif kind == "object":
            bad["weekday"] = bad["weekday"].astype("object")
        elif kind == "string":
            bad["weekday"] = bad["weekday"].astype("string")
        elif kind == "bool":
            bad["weekday"] = bad["weekday"].astype("int64") > 0
        elif kind == "missing_cat":
            vals = bad["weekday"].astype("int64").replace(6, 0)
            bad["weekday"] = pd.Series(
                pd.Categorical(
                    vals,
                    categories=pd.Index([0, 1, 2, 3, 4, 5], dtype="int64"),
                    ordered=False,
                ),
                index=bad.index,
            )
        elif kind == "extra_cat":
            bad["weekday"] = pd.Series(
                pd.Categorical(
                    bad["weekday"].astype("int64"),
                    categories=pd.Index([0, 1, 2, 3, 4, 5, 6, 7], dtype="int64"),
                    ordered=False,
                ),
                index=bad.index,
            )
        elif kind == "reordered_cat":
            bad["weekday"] = pd.Series(
                pd.Categorical(
                    bad["weekday"].astype("int64"),
                    categories=pd.Index([6, 5, 4, 3, 2, 1, 0], dtype="int64"),
                    ordered=False,
                ),
                index=bad.index,
            )
        elif kind == "int32_cat":
            bad["weekday"] = pd.Series(
                pd.Categorical(
                    bad["weekday"].astype("int32"),
                    categories=pd.Index([0, 1, 2, 3, 4, 5, 6], dtype="int32"),
                    ordered=False,
                ),
                index=bad.index,
            )
        elif kind == "ordered_true":
            bad["weekday"] = pd.Series(
                pd.Categorical(
                    bad["weekday"].astype("int64"),
                    categories=pd.Index([0, 1, 2, 3, 4, 5, 6], dtype="int64"),
                    ordered=True,
                ),
                index=bad.index,
            )
        elif kind == "nan_in_cat":
            bad.iloc[0, bad.columns.get_loc("weekday")] = np.nan
        else:
            raise AssertionError(f"Unknown corruption kind: {kind!r}")
        return bad

    cases: list[tuple[str, str]] = [
        ("int64", r"must have pd\.CategoricalDtype"),
        ("float64", r"must have pd\.CategoricalDtype"),
        ("object", r"must have pd\.CategoricalDtype"),
        ("string", r"must have pd\.CategoricalDtype"),
        ("bool", r"must have pd\.CategoricalDtype"),
        ("missing_cat", r"mismatched CategoricalDtype"),
        ("extra_cat", r"mismatched CategoricalDtype"),
        ("reordered_cat", r"mismatched CategoricalDtype"),
        ("int32_cat", r"must have int64 categories"),
        ("ordered_true", r"ordered=True; expected ordered=False"),
        ("nan_in_cat", r"must not contain null values"),
    ]

    for kind, pattern in cases:
        bad_train = _corrupt_weekday(train, kind)
        bad_val = _corrupt_weekday(val, kind)

        with pytest.raises(ValueError, match=pattern):
            build_lag_calendar_features(bad_train)
        with pytest.raises(ValueError, match=pattern):
            fit_ridge(bad_train, real_config)
        with pytest.raises(ValueError, match=pattern):
            fit_hist_gradient_boosting(bad_train, real_config)
        with pytest.raises(ValueError, match=pattern):
            ridge.predict_recursive(bad_val)
        with pytest.raises(ValueError, match=pattern):
            hgbr.predict_recursive(bad_val)
        with pytest.raises(ValueError, match=pattern):
            ridge.predict_one_step(bad_val)
        with pytest.raises(ValueError, match=pattern):
            hgbr.predict_one_step(bad_val)


def test_learned_models_leakage_proof_future_target_perturbation(
    real_config: PipelineConfig,
    real_split: SplitResult,
) -> None:
    train, val, test = real_split.train, real_split.val, real_split.test
    history_train_val = pd.concat([train, val])

    ridge = fit_ridge(train, real_config)
    hgbr = fit_hist_gradient_boosting(train, real_config)

    # 1. Recursive forecast on val must be completely invariant to corrupting
    #    val's cnt, casual, registered, and weather columns.
    val_corrupt = val.copy()
    val_corrupt["cnt"] = 999999
    val_corrupt["casual"] = 888888
    val_corrupt["registered"] = 111111
    val_corrupt["temp"] = 0.999

    for model in (ridge, hgbr):
        clean_val_rec = model.predict_recursive(val)
        corrupt_val_rec = model.predict_recursive(val_corrupt)
        pd.testing.assert_series_equal(corrupt_val_rec, clean_val_rec)

    # 2. Recursive forecast on test must be completely invariant to corrupting
    #    test's cnt, casual, registered, and weather columns.
    test_corrupt = test.copy()
    test_corrupt["cnt"] = 999999
    test_corrupt["casual"] = 888888
    test_corrupt["registered"] = 111111
    test_corrupt["temp"] = 0.999

    for model in (ridge, hgbr):
        clean_test_rec = model.predict_recursive(
            test, history_df=history_train_val
        )
        corrupt_test_rec = model.predict_recursive(
            test_corrupt, history_df=history_train_val
        )
        pd.testing.assert_series_equal(corrupt_test_rec, clean_test_rec)

    # 3. Causal one-step prefix isolation: corrupting val.iloc[k:] (including
    #    row k's own cnt!) leaves features and predictions for [:k+1] identical.
    k = 20
    val_suffix_corrupt = val.copy()
    val_suffix_corrupt.iloc[k:, val_suffix_corrupt.columns.get_loc("cnt")] = 999999
    val_suffix_corrupt.iloc[
        k:, val_suffix_corrupt.columns.get_loc("casual")
    ] = 888888
    val_suffix_corrupt.iloc[
        k:, val_suffix_corrupt.columns.get_loc("registered")
    ] = 111111
    val_suffix_corrupt.iloc[k:, val_suffix_corrupt.columns.get_loc("temp")] = 0.999

    X_val_clean, _ = build_lag_calendar_features(
        val, history_df=ridge.history_tail
    )
    X_val_corrupt, _ = build_lag_calendar_features(
        val_suffix_corrupt, history_df=ridge.history_tail
    )
    pd.testing.assert_frame_equal(
        X_val_corrupt.iloc[: k + 1], X_val_clean.iloc[: k + 1]
    )

    for model in (ridge, hgbr):
        one_clean = model.predict_one_step(val)
        one_corrupt = model.predict_one_step(val_suffix_corrupt)
        pd.testing.assert_series_equal(
            one_corrupt.iloc[: k + 1], one_clean.iloc[: k + 1]
        )

    # 4. StandardScaler inside Ridge must be fit strictly on post-warmup train rows.
    scaler = ridge.estimator.named_steps["preprocessor"].named_transformers_["lags"]
    X_train_only, _ = build_lag_calendar_features(train)
    train_lag_matrix = X_train_only[["lag_1", "lag_7", "lag_14"]].to_numpy(
        dtype=np.float64
    )
    assert int(scaler.n_samples_seen_) == len(X_train_only) == len(train) - 14
    assert np.allclose(scaler.mean_, train_lag_matrix.mean(axis=0))
    assert np.allclose(scaler.scale_, train_lag_matrix.std(axis=0, ddof=0))

    X_train_val, _ = build_lag_calendar_features(history_train_val)
    train_val_lag_mean = (
        X_train_val[["lag_1", "lag_7", "lag_14"]]
        .to_numpy(dtype=np.float64)
        .mean(axis=0)
    )
    assert not np.allclose(scaler.mean_, train_val_lag_mean)
