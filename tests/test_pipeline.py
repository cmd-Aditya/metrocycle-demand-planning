"""Contract, determinism, and zero-leakage tests for metrocycle.pipeline."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from metrocycle.config import load_config
from metrocycle.data import SplitResult, chronological_split, load_and_audit_day
from metrocycle.models import (
    evaluate_forecast,
    fit_hist_gradient_boosting,
    fit_ridge,
)
from metrocycle.pipeline import (
    MODEL_KEYS,
    DCBikeHolidayCalendar,
    PipelineArtifacts,
    build_future_calendar_frame,
    evaluate_all_models,
    generate_forward_forecast,
    main,
    run_pipeline,
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_future_calendar_matches_day_csv_conventions() -> None:
    cfg = load_config()
    audited = load_and_audit_day(cfg)

    generated = build_future_calendar_frame(
        pd.Timestamp("2010-12-31"),
        len(audited),
        data_cfg=cfg.data,
        calendar_features=cfg.models.calendar_features,
    )

    expected = audited[[cfg.data.date_column, *cfg.models.calendar_features]]
    pd.testing.assert_frame_equal(generated, expected)

    cal = DCBikeHolidayCalendar()
    dc_holidays = pd.DatetimeIndex(
        cal.holidays(start="2011-01-01", end="2012-12-31")
    ).normalize()
    # April 16, 2011 fell on Saturday -> observed Friday April 15, 2011.
    assert pd.Timestamp("2011-04-15") in dc_holidays
    # April 16, 2012 fell on Monday -> observed Monday April 16, 2012.
    assert pd.Timestamp("2012-04-16") in dc_holidays

    jan_2013 = build_future_calendar_frame(
        pd.Timestamp("2012-12-31"),
        30,
        data_cfg=cfg.data,
        calendar_features=cfg.models.calendar_features,
    )
    assert jan_2013["dteday"].iloc[0] == pd.Timestamp("2013-01-01")
    assert jan_2013["dteday"].iloc[-1] == pd.Timestamp("2013-01-30")
    assert int(jan_2013.loc[0, "holiday"]) == 1
    assert int(jan_2013.loc[0, "workingday"]) == 0
    # 2013-01-21 is MLK Day (3rd Monday of January 2013).
    assert int(jan_2013.loc[20, "holiday"]) == 1
    assert int(jan_2013.loc[20, "workingday"]) == 0


def test_run_pipeline_writes_deterministic_artifacts(tmp_path: Path) -> None:
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"

    artifacts_a = run_pipeline(horizon=14, output_dir=dir_a)
    artifacts_b = run_pipeline(horizon=14, output_dir=dir_b)

    assert isinstance(artifacts_a, PipelineArtifacts)
    assert artifacts_a.metrics_path == dir_a / "metrics.json"
    assert artifacts_a.forecast_path == dir_a / "forecast.csv"
    assert artifacts_a.metrics_path.is_file()
    assert artifacts_a.forecast_path.is_file()
    assert artifacts_a.selected_model in MODEL_KEYS

    with pytest.raises(FrozenInstanceError, match=r"cannot assign to field"):
        artifacts_a.selected_model = "ridge"  # type: ignore[misc]

    assert _sha256(artifacts_a.metrics_path) == _sha256(artifacts_b.metrics_path)
    assert _sha256(artifacts_a.forecast_path) == _sha256(artifacts_b.forecast_path)

    metrics_bytes = artifacts_a.metrics_path.read_bytes()
    assert metrics_bytes.endswith(b"\n")
    assert b"\r\n" not in metrics_bytes

    forecast_bytes = artifacts_a.forecast_path.read_bytes()
    assert forecast_bytes.endswith(b"\n")
    assert b"\r\n" not in forecast_bytes

    payload = json.loads(metrics_bytes.decode("utf-8"))
    assert payload["selected_model"] == artifacts_a.selected_model
    assert payload["horizon"] == 14
    assert set(payload["models"].keys()) == set(MODEL_KEYS)
    for model_key in MODEL_KEYS:
        assert set(payload["models"][model_key].keys()) == {"val", "test"}
        for split_name in ("val", "test"):
            assert set(payload["models"][model_key][split_name].keys()) == {
                "mae",
                "rmse",
                "wape",
            }

    forecast_csv = pd.read_csv(artifacts_a.forecast_path)
    assert list(forecast_csv.columns) == [
        "date",
        "model",
        "forecast_demand",
        "lower_demand",
        "base_demand",
        "higher_demand",
        "lower_units",
        "base_units",
        "higher_units",
        "units_at_200",
        "units_at_250",
        "units_at_300",
    ]
    assert len(forecast_csv) == 14
    assert forecast_csv["date"].iloc[0] == "2013-01-01"
    assert forecast_csv["date"].iloc[-1] == "2013-01-14"
    assert (forecast_csv["model"] == artifacts_a.selected_model).all()
    pd.testing.assert_frame_equal(artifacts_a.forecast_plan, forecast_csv)


def test_pipeline_metrics_and_selection_are_leakage_free() -> None:
    cfg = load_config()
    audited = load_and_audit_day(cfg)
    split = chronological_split(audited, cfg)

    metrics_orig, selected_orig = evaluate_all_models(split, cfg)

    expected_selected = min(
        MODEL_KEYS,
        key=lambda key: (
            metrics_orig[key]["val"]["wape"],
            metrics_orig[key]["val"]["rmse"],
            metrics_orig[key]["val"]["mae"],
            MODEL_KEYS.index(key),
        ),
    )
    assert selected_orig == expected_selected

    # Corrupting holdout test targets must never alter val metrics or selected_model.
    altered_test = split.test.copy()
    altered_test["casual"] = altered_test["casual"] * 10
    altered_test["registered"] = altered_test["registered"] * 10
    altered_test["cnt"] = altered_test["casual"] + altered_test["registered"]

    metrics_altered, selected_altered = evaluate_all_models(
        SplitResult(train=split.train, val=split.val, test=altered_test),
        cfg,
    )
    assert selected_altered == selected_orig
    for model_key in MODEL_KEYS:
        assert metrics_altered[model_key]["val"] == metrics_orig[model_key]["val"]

    # Holdout test evaluation for learned models must use train-only fitted estimators.
    train_val = pd.concat([split.train, split.val])
    ridge_train = fit_ridge(split.train, cfg)
    hgbr_train = fit_hist_gradient_boosting(split.train, cfg)

    expected_ridge_test = evaluate_forecast(
        split.test["cnt"],
        ridge_train.predict_recursive(split.test, history_df=train_val),
    )
    expected_hgbr_test = evaluate_forecast(
        split.test["cnt"],
        hgbr_train.predict_recursive(split.test, history_df=train_val),
    )
    assert metrics_orig["ridge"]["test"] == expected_ridge_test
    assert metrics_orig["hgbr"]["test"] == expected_hgbr_test

    forecast_7, plan_7 = generate_forward_forecast(
        audited,
        selected_orig,  # type: ignore[arg-type]
        7,
        cfg,
    )
    forecast_14, _ = generate_forward_forecast(
        audited,
        selected_orig,  # type: ignore[arg-type]
        14,
        cfg,
    )
    assert forecast_7.index[0] == pd.Timestamp("2013-01-01")
    assert plan_7.forecast_name == selected_orig
    assert np.allclose(
        forecast_7.to_numpy(),
        forecast_14.iloc[:7].to_numpy(),
        rtol=0.0,
        atol=1e-12,
    )


def test_pipeline_cli_entrypoint(tmp_path: Path) -> None:
    exit_code = main(["--output-dir", str(tmp_path)])
    assert exit_code == 0

    metrics_file = tmp_path / "metrics.json"
    forecast_file = tmp_path / "forecast.csv"
    assert metrics_file.is_file()
    assert forecast_file.is_file()

    forecast_df = pd.read_csv(forecast_file)
    assert len(forecast_df) == 14
    assert forecast_df["date"].iloc[0] == "2013-01-01"


def test_future_calendar_rejects_invalid_inputs() -> None:
    cfg = load_config()
    base_date = pd.Timestamp("2012-12-31")

    for bad_horizon in (True, False, 1.5, "7", 0, -5):
        with pytest.raises(ValueError, match=r"horizon must be an integer >= 1"):
            build_future_calendar_frame(
                base_date,
                bad_horizon,  # type: ignore[arg-type]
                data_cfg=cfg.data,
                calendar_features=cfg.models.calendar_features,
            )

    for bad_start in (True, -1, 1.5):
        with pytest.raises(ValueError, match=r"start_index must be an integer >= 0"):
            build_future_calendar_frame(
                base_date,
                7,
                data_cfg=cfg.data,
                calendar_features=cfg.models.calendar_features,
                start_index=bad_start,  # type: ignore[arg-type]
            )

    with pytest.raises(ValueError, match=r"timezone-naive"):
        build_future_calendar_frame(
            pd.Timestamp("2012-12-31", tz="UTC"),
            7,
            data_cfg=cfg.data,
            calendar_features=cfg.models.calendar_features,
        )

    for bad_date in (pd.NaT, "2012-12-31"):
        with pytest.raises(ValueError, match=r"valid non-null pd\.Timestamp"):
            build_future_calendar_frame(
                bad_date,  # type: ignore[arg-type]
                7,
                data_cfg=cfg.data,
                calendar_features=cfg.models.calendar_features,
            )

    for bad_feature in ("weathersit", "yr", "season"):
        with pytest.raises(ValueError, match=r"Unsupported non-derivable calendar feature"):
            build_future_calendar_frame(
                base_date,
                7,
                data_cfg=cfg.data,
                calendar_features=("weekday", bad_feature),
            )

    with pytest.raises(ValueError, match=r"calendar_features must not be empty"):
        build_future_calendar_frame(
            base_date,
            7,
            data_cfg=cfg.data,
            calendar_features=(),
        )

    with pytest.raises(ValueError, match=r"calendar_features must be a sequence"):
        build_future_calendar_frame(
            base_date,
            7,
            data_cfg=cfg.data,
            calendar_features="weekday",  # type: ignore[arg-type]
        )

    with pytest.raises(ValueError, match=r"duplicate columns"):
        build_future_calendar_frame(
            base_date,
            7,
            data_cfg=cfg.data,
            calendar_features=("weekday", "weekday"),
        )
