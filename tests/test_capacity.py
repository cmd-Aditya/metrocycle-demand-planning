"""Contract, boundary, config, and zero-leakage tests for Phase 3 capacity planning."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
import math
from pathlib import Path
from types import MappingProxyType

import numpy as np
import pandas as pd
import pytest
import yaml

from metrocycle.capacity import (
    SCENARIO_NAMES,
    CapacityPlan,
    build_capacity_scenarios,
    compute_coverage_units,
    compute_threshold_sensitivity,
)
from metrocycle.config import (
    CapacityConfig,
    PipelineConfig,
    ScenarioConfig,
    find_project_root,
    load_config,
)
from metrocycle.data import chronological_split, load_and_audit_day
from metrocycle.models import (
    fit_hist_gradient_boosting,
    fit_ridge,
    moving_average_7,
    seasonal_naive,
)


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


def _make_custom_capacity_config(
    *,
    lower_mult: float = 0.90,
    base_mult: float = 1.00,
    higher_mult: float = 1.10,
    lower_rpu: float = 250.0,
    base_rpu: float = 250.0,
    higher_rpu: float = 250.0,
    min_units: int = 0,
    negative_forecast_policy: str = "clamp_zero",
    sensitivity_thresholds: tuple[float, ...] = (200.0, 250.0, 300.0),
) -> CapacityConfig:
    return CapacityConfig(
        scenarios={
            "lower": ScenarioConfig(
                demand_multiplier=lower_mult,
                rentals_per_unit=lower_rpu,
            ),
            "base": ScenarioConfig(
                demand_multiplier=base_mult,
                rentals_per_unit=base_rpu,
            ),
            "higher": ScenarioConfig(
                demand_multiplier=higher_mult,
                rentals_per_unit=higher_rpu,
            ),
        },
        rounding_rule="ceil",
        negative_forecast_policy=negative_forecast_policy,  # type: ignore[arg-type]
        min_units=min_units,
        sensitivity_rentals_per_unit=sensitivity_thresholds,
    )


def test_capacity_scenarios_hand_computed_values() -> None:
    cfg = load_config()
    demand = pd.Series([0.0, 250.0, 250.01, 1790.0], name="demo")

    plan = build_capacity_scenarios(demand, cfg)
    assert isinstance(plan, CapacityPlan)
    assert plan.forecast_name == "demo"
    assert SCENARIO_NAMES == ("lower", "base", "higher")

    expected_scenario_cols = (
        "forecast_demand",
        "lower_demand",
        "base_demand",
        "higher_demand",
        "lower_units",
        "base_units",
        "higher_units",
    )
    assert tuple(plan.scenarios.columns) == expected_scenario_cols
    assert tuple(plan.sensitivity.columns) == (
        "units_at_200",
        "units_at_250",
        "units_at_300",
    )

    for col in ("forecast_demand", "lower_demand", "base_demand", "higher_demand"):
        assert plan.scenarios[col].dtype == np.dtype("float64")
    for col in ("lower_units", "base_units", "higher_units"):
        assert plan.scenarios[col].dtype == np.dtype("int64")
    for col in plan.sensitivity.columns:
        assert plan.sensitivity[col].dtype == np.dtype("int64")

    assert np.allclose(
        plan.scenarios["forecast_demand"].to_numpy(),
        [0.0, 250.0, 250.01, 1790.0],
        rtol=0.0,
        atol=1e-12,
    )
    assert np.allclose(
        plan.scenarios["lower_demand"].to_numpy(),
        [0.0, 225.0, 225.009, 1611.0],
        rtol=0.0,
        atol=1e-12,
    )
    assert np.allclose(
        plan.scenarios["base_demand"].to_numpy(),
        [0.0, 250.0, 250.01, 1790.0],
        rtol=0.0,
        atol=1e-12,
    )
    assert np.allclose(
        plan.scenarios["higher_demand"].to_numpy(),
        [0.0, 275.0, 275.011, 1969.0],
        rtol=0.0,
        atol=1e-12,
    )

    assert plan.scenarios["lower_units"].tolist() == [0, 1, 1, 7]
    assert plan.scenarios["base_units"].tolist() == [0, 1, 2, 8]
    assert plan.scenarios["higher_units"].tolist() == [0, 2, 2, 8]

    assert plan.sensitivity["units_at_200"].tolist() == [0, 2, 2, 9]
    assert plan.sensitivity["units_at_250"].tolist() == [0, 1, 2, 8]
    assert plan.sensitivity["units_at_300"].tolist() == [0, 1, 1, 6]

    full_df = plan.to_dataframe(include_sensitivity=True)
    assert tuple(full_df.columns) == expected_scenario_cols + tuple(
        plan.sensitivity.columns
    )
    scen_only_df = plan.to_dataframe(include_sensitivity=False)
    pd.testing.assert_frame_equal(scen_only_df, plan.scenarios)

    summary = plan.summary()
    assert tuple(summary.columns) == (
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
    for col in (
        "demand_multiplier",
        "rentals_per_unit",
        "total_demand",
        "mean_demand",
        "peak_demand",
        "mean_units",
    ):
        assert summary[col].dtype == np.dtype("float64")
    for col in ("total_units", "peak_units"):
        assert summary[col].dtype == np.dtype("int64")

    assert summary["scenario"].tolist() == ["lower", "base", "higher"]
    assert summary["demand_multiplier"].tolist() == [0.9, 1.0, 1.1]
    assert summary["rentals_per_unit"].tolist() == [250.0, 250.0, 250.0]
    assert np.allclose(
        summary["total_demand"].to_numpy(),
        [2061.009, 2290.01, 2519.011],
        rtol=0.0,
        atol=1e-11,
    )
    assert np.allclose(
        summary["mean_demand"].to_numpy(),
        [515.25225, 572.5025, 629.75275],
        rtol=0.0,
        atol=1e-11,
    )
    assert np.allclose(
        summary["peak_demand"].to_numpy(),
        [1611.0, 1790.0, 1969.0],
        rtol=0.0,
        atol=1e-11,
    )
    assert summary["total_units"].tolist() == [9, 11, 12]
    assert summary["mean_units"].tolist() == [2.25, 2.75, 3.0]
    assert summary["peak_units"].tolist() == [7, 8, 8]

    unnamed_plan = build_capacity_scenarios(pd.Series([100.0, 250.0]), cfg)
    assert unnamed_plan.forecast_name == "forecast"
    blank_name_plan = build_capacity_scenarios(
        pd.Series([100.0, 250.0], name="   "), cfg
    )
    assert blank_name_plan.forecast_name == "forecast"


def test_capacity_boundary_rounding_and_zero_handling() -> None:
    boundary_demand = pd.Series(
        [-0.0, 0.0, 0.0001, 249.9999999, 250.0, 250.0000001],
        name="boundary",
    )
    units = compute_coverage_units(boundary_demand, 250.0, name="units")
    assert units.name == "units"
    assert units.dtype == np.dtype("int64")
    assert units.tolist() == [0, 0, 1, 1, 1, 2]

    # Float64 preservation prior to ceil() prevents 250.0000001 from rounding to 1.
    plan = build_capacity_scenarios(boundary_demand)
    assert plan.scenarios["base_units"].tolist() == [0, 0, 1, 1, 1, 2]

    # -0.0 signbits must be eliminated in all demand columns.
    for col in ("forecast_demand", "lower_demand", "base_demand", "higher_demand"):
        first_val = float(plan.scenarios[col].iloc[0])
        assert first_val == 0.0
        assert math.copysign(1.0, first_val) > 0.0

    # min_units floor applies after ceil().
    floor_cfg = _make_custom_capacity_config(min_units=3)
    floor_plan = build_capacity_scenarios(
        pd.Series([0.0, 250.0, 1790.0], name="floor"),
        floor_cfg,
    )
    assert floor_plan.scenarios["base_units"].tolist() == [3, 3, 8]
    assert floor_plan.sensitivity["units_at_300"].tolist() == [3, 3, 6]

    # Fractional thresholds format deterministically as units_at_<int>_<frac>.
    frac_sens = compute_threshold_sensitivity(
        pd.Series([0.0, 225.5, 225.51]),
        thresholds=[225.5, 100],
    )
    assert tuple(frac_sens.columns) == ("units_at_225_5", "units_at_100")
    assert frac_sens["units_at_225_5"].tolist() == [0, 1, 2]
    assert frac_sens["units_at_100"].tolist() == [0, 3, 3]


def test_capacity_negative_forecast_clamping_and_reject_policy() -> None:
    neg_series = pd.Series([-100.0, -0.001, -0.0, 250.0], name="neg")

    clamp_cfg = _make_custom_capacity_config(negative_forecast_policy="clamp_zero")
    clamp_plan = build_capacity_scenarios(neg_series, clamp_cfg)
    for col in ("forecast_demand", "lower_demand", "base_demand", "higher_demand"):
        vals = clamp_plan.scenarios[col].to_numpy()
        assert np.all(vals[:3] == 0.0)
        for v in vals[:3]:
            assert math.copysign(1.0, float(v)) > 0.0
    assert clamp_plan.scenarios["lower_units"].tolist() == [0, 0, 0, 1]
    assert clamp_plan.scenarios["base_units"].tolist() == [0, 0, 0, 1]
    assert clamp_plan.scenarios["higher_units"].tolist() == [0, 0, 0, 2]
    assert clamp_plan.sensitivity["units_at_200"].tolist() == [0, 0, 0, 2]

    reject_cfg = _make_custom_capacity_config(negative_forecast_policy="reject")
    with pytest.raises(
        ValueError,
        match=r"must not contain negative values when negative_forecast_policy='reject'",
    ):
        build_capacity_scenarios(neg_series, reject_cfg)

    with pytest.raises(
        ValueError,
        match=r"must not contain negative values when negative_forecast_policy='reject'",
    ):
        compute_coverage_units(
            neg_series, 250.0, negative_forecast_policy="reject"
        )

    with pytest.raises(
        ValueError,
        match=r"must not contain negative values when negative_forecast_policy='reject'",
    ):
        compute_threshold_sensitivity(neg_series, config=reject_cfg)

    # -0.0 alone is not strictly negative and must be normalized to +0.0 under 'reject'.
    neg_zero_only = pd.Series([-0.0, 250.0], name="neg_zero")
    clean_plan = build_capacity_scenarios(neg_zero_only, reject_cfg)
    assert math.copysign(1.0, float(clean_plan.scenarios["forecast_demand"].iloc[0])) > 0.0
    assert clean_plan.scenarios["base_units"].tolist() == [0, 1]


def test_capacity_rejects_invalid_forecast_inputs() -> None:
    for bad_input in ([100.0], np.array([100.0]), pd.DataFrame({"cnt": [100.0]}), 100.0):
        with pytest.raises(TypeError, match=r"must be a pd\.Series"):
            build_capacity_scenarios(bad_input)  # type: ignore[arg-type]
        with pytest.raises(TypeError, match=r"must be a pd\.Series"):
            compute_coverage_units(bad_input, 250.0)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match=r"must not be empty"):
        build_capacity_scenarios(pd.Series([], dtype="float64"))

    invalid_series: list[tuple[pd.Series, str]] = [
        (pd.Series([True, False], dtype="bool"), r"boolean dtype"),
        (pd.Series([True, pd.NA], dtype="boolean"), r"boolean dtype"),
        (pd.Series([1 + 2j, 3 + 0j], dtype="complex128"), r"real-valued numeric"),
        (pd.Series(["100", "200"], dtype="object"), r"must be numeric"),
        (pd.Series(["100", "200"], dtype="string"), r"must be numeric"),
        (
            pd.Series(pd.date_range("2020-01-01", periods=2), dtype="datetime64[ns]"),
            r"must be numeric",
        ),
        (
            pd.Series(pd.to_timedelta([1, 2], unit="D")),
            r"must be numeric",
        ),
        (
            pd.Series(pd.Categorical([100, 200])),
            r"must be numeric",
        ),
        (
            pd.Series([100.0, np.nan], dtype="float64"),
            r"must not contain null or NaN values",
        ),
        (
            pd.Series([100, pd.NA], dtype="Int64"),
            r"must not contain null or NaN values",
        ),
        (
            pd.Series([100.0, pd.NA], dtype="Float64"),
            r"must not contain null or NaN values",
        ),
        (
            pd.Series([100.0, np.inf], dtype="float64"),
            r"must contain only finite values",
        ),
        (
            pd.Series([100.0, -np.inf], dtype="float64"),
            r"must contain only finite values",
        ),
    ]
    for bad_series, pattern in invalid_series:
        with pytest.raises(ValueError, match=pattern):
            build_capacity_scenarios(bad_series)

    valid = pd.Series([100.0, 250.0], name="ok")
    for bad_rpu, pattern in (
        (True, r"rentals_per_unit must be a finite number"),
        (0.0, r"rentals_per_unit must be > 0\.0"),
        (-10.0, r"rentals_per_unit must be > 0\.0"),
        (float("nan"), r"rentals_per_unit must be finite"),
        (float("inf"), r"rentals_per_unit must be finite"),
        ("250", r"rentals_per_unit must be a finite number"),
    ):
        with pytest.raises(ValueError, match=pattern):
            compute_coverage_units(valid, bad_rpu)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match=r"Unsupported rounding_rule"):
        compute_coverage_units(valid, 250.0, rounding_rule="round")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match=r"min_units must be >= 0"):
        compute_coverage_units(valid, 250.0, min_units=-1)

    with pytest.raises(ValueError, match=r"min_units must be an integer \(not bool\)"):
        compute_coverage_units(valid, 250.0, min_units=True)

    with pytest.raises(ValueError, match=r"Unsupported negative_forecast_policy"):
        compute_coverage_units(
            valid, 250.0, negative_forecast_policy="ignore"  # type: ignore[arg-type]
        )

    with pytest.raises(ValueError, match=r"name must be a non-empty string"):
        compute_coverage_units(valid, 250.0, name="   ")

    with pytest.raises(
        ValueError,
        match=r"config must be PipelineConfig, CapacityConfig, or None",
    ):
        build_capacity_scenarios(valid, config="invalid")  # type: ignore[arg-type]

    # Overflow checks before casting to int64.
    with pytest.raises(ValueError, match=r"overflowed to non-finite values"):
        compute_coverage_units(pd.Series([1e308]), 0.5)

    with pytest.raises(ValueError, match=r"Computed unit counts exceed int64 range"):
        compute_coverage_units(pd.Series([1e20]), 1.0)

    overflow_cfg = _make_custom_capacity_config(lower_mult=2.0)
    with pytest.raises(ValueError, match=r"overflowed to non-finite values"):
        build_capacity_scenarios(pd.Series([1e308]), overflow_cfg)

    with pytest.raises(ValueError, match=r"Computed unit counts exceed int64 range"):
        build_capacity_scenarios(pd.Series([1e22]))

    # Direct CapacityPlan validation and to_dataframe guards.
    base_plan = build_capacity_scenarios(valid)
    with pytest.raises(ValueError, match=r"forecast_name must be a non-empty string"):
        CapacityPlan(
            forecast_name="  ",
            scenarios=base_plan.scenarios,
            sensitivity=base_plan.sensitivity,
            config=base_plan.config,
        )

    with pytest.raises(ValueError, match=r"config must be a CapacityConfig instance"):
        CapacityPlan(
            forecast_name="valid",
            scenarios=base_plan.scenarios,
            sensitivity=base_plan.sensitivity,
            config="not_a_config",  # type: ignore[arg-type]
        )

    with pytest.raises(TypeError, match=r"scenarios must be a pd\.DataFrame"):
        CapacityPlan(
            forecast_name="valid",
            scenarios="not_a_df",  # type: ignore[arg-type]
            sensitivity=base_plan.sensitivity,
            config=base_plan.config,
        )

    bad_cols = base_plan.scenarios.drop(columns=["higher_units"])
    with pytest.raises(ValueError, match=r"scenarios columns must be"):
        CapacityPlan(
            forecast_name="valid",
            scenarios=bad_cols,
            sensitivity=base_plan.sensitivity,
            config=base_plan.config,
        )

    bad_dtype_df = base_plan.scenarios.copy()
    bad_dtype_df["base_units"] = bad_dtype_df["base_units"].astype("float64")
    with pytest.raises(ValueError, match=r"scenarios\['base_units'\] must have dtype int64"):
        CapacityPlan(
            forecast_name="valid",
            scenarios=bad_dtype_df,
            sensitivity=base_plan.sensitivity,
            config=base_plan.config,
        )

    neg_demand_df = base_plan.scenarios.copy()
    neg_demand_df.iloc[0, neg_demand_df.columns.get_loc("base_demand")] = -1.0
    with pytest.raises(ValueError, match=r"scenarios\['base_demand'\] must be non-negative"):
        CapacityPlan(
            forecast_name="valid",
            scenarios=neg_demand_df,
            sensitivity=base_plan.sensitivity,
            config=base_plan.config,
        )

    misaligned_sens = base_plan.sensitivity.copy()
    misaligned_sens.index = pd.RangeIndex(10, 12)
    with pytest.raises(
        ValueError,
        match=r"scenarios and sensitivity must have identical aligned indices",
    ):
        CapacityPlan(
            forecast_name="valid",
            scenarios=base_plan.scenarios,
            sensitivity=misaligned_sens,
            config=base_plan.config,
        )

    with pytest.raises(ValueError, match=r"include_sensitivity must be a bool"):
        base_plan.to_dataframe(include_sensitivity=1)  # type: ignore[arg-type]

    base_plan.sensitivity.columns = ["base_units", "units_at_250", "units_at_300"]
    with pytest.raises(
        ValueError,
        match=r"scenarios and sensitivity must not share column names",
    ):
        base_plan.to_dataframe(include_sensitivity=True)


def test_capacity_preserves_index_dtypes_isolation_and_determinism() -> None:
    indices: list[pd.Index] = [
        pd.date_range("2012-09-13", periods=3, freq="D", name="dteday").as_unit("ns"),
        pd.Index(["mon", "tue", "wed"], name="day_label"),
        pd.RangeIndex(start=512, stop=515, step=1, name="row_id"),
    ]
    for idx in indices:
        forecast = pd.Series([100.0, 250.5, 600.0], index=idx, name="test_idx")
        forecast_snapshot = forecast.copy(deep=True)

        plan_a = build_capacity_scenarios(forecast)
        plan_b = build_capacity_scenarios(forecast)
        units_a = compute_coverage_units(forecast, 250.0, name="u")
        sens_a = compute_threshold_sensitivity(forecast)

        assert plan_a.scenarios.index.equals(idx)
        assert plan_a.sensitivity.index.equals(idx)
        assert plan_a.to_dataframe().index.equals(idx)
        assert units_a.index.equals(idx)
        assert sens_a.index.equals(idx)

        pd.testing.assert_series_equal(forecast, forecast_snapshot)
        pd.testing.assert_frame_equal(plan_a.scenarios, plan_b.scenarios)
        pd.testing.assert_frame_equal(plan_a.sensitivity, plan_b.sensitivity)
        pd.testing.assert_frame_equal(plan_a.to_dataframe(), plan_b.to_dataframe())
        pd.testing.assert_frame_equal(plan_a.summary(), plan_b.summary())

    # Deep-copy isolation: mutating to_dataframe() or caller frames never leaks.
    base_series = pd.Series([100.0, 300.0], name="iso")
    plan = build_capacity_scenarios(base_series)
    df_out = plan.to_dataframe()
    df_out.iloc[0, df_out.columns.get_loc("base_units")] = 999999
    df_out.iloc[0, df_out.columns.get_loc("units_at_200")] = 888888
    assert plan.scenarios["base_units"].iloc[0] == 1
    assert plan.sensitivity["units_at_200"].iloc[0] == 1
    assert plan.to_dataframe()["base_units"].iloc[0] == 1

    scen_copy = plan.scenarios.copy(deep=True)
    sens_copy = plan.sensitivity.copy(deep=True)
    isolated_plan = CapacityPlan(
        forecast_name="iso2",
        scenarios=scen_copy,
        sensitivity=sens_copy,
        config=plan.config,
    )
    scen_copy.iloc[0, scen_copy.columns.get_loc("base_units")] = 777777
    sens_copy.iloc[0, sens_copy.columns.get_loc("units_at_200")] = 666666
    assert isolated_plan.scenarios["base_units"].iloc[0] == 1
    assert isolated_plan.sensitivity["units_at_200"].iloc[0] == 1

    # Duplicate index labels must not trigger Cartesian join row explosion.
    dup_series = pd.Series([100.0, 260.0], index=pd.Index(["dup", "dup"]), name="dup")
    dup_plan = build_capacity_scenarios(dup_series)
    dup_joined = dup_plan.to_dataframe(include_sensitivity=True)
    assert len(dup_joined) == 2
    assert dup_joined["base_units"].tolist() == [1, 2]
    assert dup_joined["units_at_200"].tolist() == [1, 2]


def test_capacity_reads_thresholds_from_yaml_not_hardcoded(tmp_path: Path) -> None:
    def _mutate_capacity(raw: dict[str, object]) -> None:
        raw["capacity"] = {
            "rounding_rule": "ceil",
            "negative_forecast_policy": "reject",
            "min_units": 2,
            "scenarios": {
                "lower": {"demand_multiplier": 0.80, "rentals_per_unit": 150.0},
                "base": {"demand_multiplier": 1.05, "rentals_per_unit": 200.0},
                "higher": {"demand_multiplier": 1.30, "rentals_per_unit": 300.0},
            },
            "sensitivity_rentals_per_unit": [100.0, 225.5, 400.0],
        }

    custom_path = _write_custom_yaml(tmp_path, "custom_capacity.yaml", _mutate_capacity)
    custom_cfg = load_config(custom_path)
    default_cfg = load_config()

    demand = pd.Series([100.0, 500.0], name="yaml_test")
    custom_plan = build_capacity_scenarios(demand, custom_cfg)
    default_plan = build_capacity_scenarios(demand, default_cfg)

    assert tuple(custom_plan.sensitivity.columns) == (
        "units_at_100",
        "units_at_225_5",
        "units_at_400",
    )
    assert custom_plan.scenarios["lower_units"].tolist() == [2, 3]
    assert custom_plan.scenarios["base_units"].tolist() == [2, 3]
    assert custom_plan.scenarios["higher_units"].tolist() == [2, 3]
    assert custom_plan.sensitivity["units_at_100"].tolist() == [2, 6]
    assert custom_plan.sensitivity["units_at_225_5"].tolist() == [2, 3]
    assert custom_plan.sensitivity["units_at_400"].tolist() == [2, 2]
    assert not custom_plan.scenarios.equals(default_plan.scenarios)

    # Explicit thresholds override config thresholds while honoring config policies.
    explicit_sens = compute_threshold_sensitivity(
        demand, thresholds=[125.0, 225.5], config=custom_cfg
    )
    assert tuple(explicit_sens.columns) == ("units_at_125", "units_at_225_5")
    assert explicit_sens["units_at_125"].tolist() == [2, 4]
    assert explicit_sens["units_at_225_5"].tolist() == [2, 3]


def test_capacity_config_validation_and_immutability(tmp_path: Path) -> None:
    cfg = load_config()
    assert isinstance(cfg.capacity, CapacityConfig)
    assert cfg.capacity.rounding_rule == "ceil"
    assert cfg.capacity.negative_forecast_policy == "clamp_zero"
    assert cfg.capacity.min_units == 0
    assert tuple(cfg.capacity.scenarios.keys()) == ("lower", "base", "higher")
    assert isinstance(cfg.capacity.scenarios, MappingProxyType)
    assert cfg.capacity.sensitivity_rentals_per_unit == (200.0, 250.0, 300.0)
    assert cfg.capacity.scenarios["lower"] == ScenarioConfig(0.90, 250.0)
    assert cfg.capacity.scenarios["base"] == ScenarioConfig(1.00, 250.0)
    assert cfg.capacity.scenarios["higher"] == ScenarioConfig(1.10, 250.0)

    # Frozen dataclasses and MappingProxyType prevent mutation.
    with pytest.raises(FrozenInstanceError, match=r"cannot assign to field"):
        cfg.capacity.min_units = 5  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError, match=r"cannot assign to field"):
        cfg.capacity.scenarios["base"].demand_multiplier = 2.0  # type: ignore[misc]
    with pytest.raises(TypeError, match=r"does not support item assignment"):
        cfg.capacity.scenarios["base"] = ScenarioConfig(1.0, 300.0)  # type: ignore[index]

    # Canonical scenario key ordering regardless of caller dict order, and copy isolation.
    src_scenarios = {
        "higher": ScenarioConfig(1.2, 250.0),
        "base": ScenarioConfig(1.0, 250.0),
        "lower": ScenarioConfig(0.8, 250.0),
    }
    ordered_cap = CapacityConfig(scenarios=src_scenarios)
    src_scenarios["base"] = ScenarioConfig(9.9, 999.0)
    assert tuple(ordered_cap.scenarios.keys()) == ("lower", "base", "higher")
    assert ordered_cap.scenarios["base"].demand_multiplier == 1.0

    # Invalid YAML cases.
    invalid_yaml_cases: list[tuple[str, object, str]] = [
        (
            "missing_capacity.yaml",
            lambda raw: raw.pop("capacity"),
            r"Missing required config section: 'capacity'",
        ),
        (
            "extra_section.yaml",
            lambda raw: raw.__setitem__("extra", {}),
            r"Unexpected config section\(s\): 'extra'",
        ),
        (
            "missing_cap_key.yaml",
            lambda raw: raw["capacity"].pop("min_units"),
            r"Missing required config key\(s\): capacity\.min_units",
        ),
        (
            "extra_cap_key.yaml",
            lambda raw: raw["capacity"].__setitem__("extra_key", 1),
            r"Unexpected config key\(s\): capacity\.extra_key",
        ),
        (
            "missing_scenario.yaml",
            lambda raw: raw["capacity"]["scenarios"].pop("higher"),
            r"Missing required config key\(s\): capacity\.scenarios\.higher",
        ),
        (
            "extra_scenario.yaml",
            lambda raw: raw["capacity"]["scenarios"].__setitem__(
                "extreme", {"demand_multiplier": 1.5, "rentals_per_unit": 250.0}
            ),
            r"Unexpected config key\(s\): capacity\.scenarios\.extreme",
        ),
        (
            "missing_scenario_key.yaml",
            lambda raw: raw["capacity"]["scenarios"]["base"].pop("rentals_per_unit"),
            r"Missing required config key\(s\): capacity\.scenarios\.base\.rentals_per_unit",
        ),
        (
            "bad_rounding.yaml",
            lambda raw: raw["capacity"].__setitem__("rounding_rule", "floor"),
            r"Unsupported capacity\.rounding_rule",
        ),
        (
            "bad_policy.yaml",
            lambda raw: raw["capacity"].__setitem__("negative_forecast_policy", "ignore"),
            r"Unsupported capacity\.negative_forecast_policy",
        ),
        (
            "neg_min_units.yaml",
            lambda raw: raw["capacity"].__setitem__("min_units", -1),
            r"capacity\.min_units must be >= 0",
        ),
        (
            "bool_min_units.yaml",
            lambda raw: raw["capacity"].__setitem__("min_units", True),
            r"capacity\.min_units must be an integer \(not bool\)",
        ),
        (
            "zero_mult.yaml",
            lambda raw: raw["capacity"]["scenarios"]["lower"].__setitem__(
                "demand_multiplier", 0.0
            ),
            r"capacity\.scenarios\.demand_multiplier must be > 0\.0",
        ),
        (
            "bool_rpu.yaml",
            lambda raw: raw["capacity"]["scenarios"]["base"].__setitem__(
                "rentals_per_unit", True
            ),
            r"capacity\.scenarios\.rentals_per_unit must be a finite number",
        ),
        (
            "empty_sensitivity.yaml",
            lambda raw: raw["capacity"].__setitem__(
                "sensitivity_rentals_per_unit", []
            ),
            r"capacity\.sensitivity_rentals_per_unit must not be empty",
        ),
        (
            "zero_sensitivity.yaml",
            lambda raw: raw["capacity"].__setitem__(
                "sensitivity_rentals_per_unit", [200.0, 0.0]
            ),
            r"capacity\.sensitivity_rentals_per_unit\[1\] must be > 0\.0",
        ),
        (
            "dup_int_float_sensitivity.yaml",
            lambda raw: raw["capacity"].__setitem__(
                "sensitivity_rentals_per_unit", [200, 200.0]
            ),
            r"capacity\.sensitivity_rentals_per_unit must not contain duplicate",
        ),
        (
            "bool_sensitivity.yaml",
            lambda raw: raw["capacity"].__setitem__(
                "sensitivity_rentals_per_unit", [True, 250.0]
            ),
            r"capacity\.sensitivity_rentals_per_unit\[0\] must be a finite number",
        ),
    ]
    for filename, mutator, pattern in invalid_yaml_cases:
        cfg_path = _write_custom_yaml(tmp_path, filename, mutator)
        with pytest.raises(ValueError, match=pattern):
            load_config(cfg_path)

    # Direct constructor rejections for NaN/inf/types.
    for bad_val, pattern in (
        (float("nan"), r"must be finite"),
        (float("inf"), r"must be finite"),
        (-1.0, r"must be > 0\.0"),
        ("1.0", r"must be a finite number"),
    ):
        with pytest.raises(ValueError, match=pattern):
            ScenarioConfig(demand_multiplier=bad_val, rentals_per_unit=250.0)  # type: ignore[arg-type]

    with pytest.raises(ValueError, match=r"must be finite"):
        CapacityConfig(
            scenarios=_make_custom_capacity_config().scenarios,
            sensitivity_rentals_per_unit=(200.0, float("nan")),
        )

    with pytest.raises(ValueError, match=r"capacity\.scenarios has unexpected scenario"):
        CapacityConfig(
            scenarios={
                "lower": ScenarioConfig(0.9, 250.0),
                "base": ScenarioConfig(1.0, 250.0),
                "higher": ScenarioConfig(1.1, 250.0),
                "extra": ScenarioConfig(1.2, 250.0),
            }
        )

    with pytest.raises(ValueError, match=r"capacity must be a CapacityConfig instance"):
        PipelineConfig(
            paths=cfg.paths,
            data=cfg.data,
            split=cfg.split,
            models=cfg.models,
            project_root=cfg.project_root,
            capacity="invalid",  # type: ignore[arg-type]
        )


def test_capacity_integrates_with_phase2_forecasters_and_zero_leakage() -> None:
    cfg = load_config()
    df = load_and_audit_day(cfg)
    split = chronological_split(df, cfg)
    train, val, test = split.train, split.val, split.test
    history_train_val = pd.concat([train, val])

    # Baseline integration.
    snaive_val = seasonal_naive(train, horizon=len(val))
    ma7_val = moving_average_7(train, horizon=len(val))
    for baseline_pred, expected_name in (
        (snaive_val, "seasonal_naive"),
        (ma7_val, "moving_average_7"),
    ):
        plan = build_capacity_scenarios(baseline_pred, cfg)
        assert plan.forecast_name == expected_name
        assert plan.scenarios.index.equals(val.index)
        assert plan.sensitivity.index.equals(val.index)
        assert len(plan.to_dataframe()) == len(val)
        assert plan.summary()["scenario"].tolist() == ["lower", "base", "higher"]

    # Learned forecasters integration + zero-leakage check.
    ridge = fit_ridge(train, cfg)
    hgbr = fit_hist_gradient_boosting(train, cfg)

    val_corrupt = val.copy(deep=True)
    val_corrupt["cnt"] = 999999
    val_corrupt["casual"] = 888888
    val_corrupt["registered"] = 111111
    val_corrupt["temp"] = 0.999

    test_corrupt = test.copy(deep=True)
    test_corrupt["cnt"] = 999999
    test_corrupt["casual"] = 888888
    test_corrupt["registered"] = 111111
    test_corrupt["temp"] = 0.999

    for model in (ridge, hgbr):
        clean_val_pred = model.predict_recursive(val)
        corrupt_val_pred = model.predict_recursive(val_corrupt)
        clean_val_plan = build_capacity_scenarios(clean_val_pred, cfg)
        corrupt_val_plan = build_capacity_scenarios(corrupt_val_pred, cfg)

        assert clean_val_plan.forecast_name == model.name
        assert clean_val_plan.scenarios.index.equals(val.index)
        pd.testing.assert_frame_equal(
            clean_val_plan.scenarios, corrupt_val_plan.scenarios
        )
        pd.testing.assert_frame_equal(
            clean_val_plan.sensitivity, corrupt_val_plan.sensitivity
        )

        clean_test_pred = model.predict_recursive(test, history_df=history_train_val)
        corrupt_test_pred = model.predict_recursive(
            test_corrupt, history_df=history_train_val
        )
        clean_test_plan = build_capacity_scenarios(clean_test_pred, cfg)
        corrupt_test_plan = build_capacity_scenarios(corrupt_test_pred, cfg)

        assert clean_test_plan.forecast_name == model.name
        assert clean_test_plan.scenarios.index.equals(test.index)
        pd.testing.assert_frame_equal(
            clean_test_plan.scenarios, corrupt_test_plan.scenarios
        )
        pd.testing.assert_frame_equal(
            clean_test_plan.sensitivity, corrupt_test_plan.sensitivity
        )
