"""Contract tests for leakage-free chronological train/val/test splitting."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import pandas as pd
import pandera.pandas as pa
import pytest
import yaml

from metrocycle.config import PipelineConfig, find_project_root, load_config
from metrocycle.data import (
    SplitResult,
    chronological_split,
    compute_split_sizes,
    load_and_audit_day,
    validate_day_data,
)


def _cat_series(
    values: np.ndarray,
    domain: tuple[int, ...],
    *,
    ordered: bool,
) -> pd.Series:
    dtype = pd.CategoricalDtype(
        categories=pd.Index(domain, dtype="int64"),
        ordered=ordered,
    )
    return pd.Series(pd.Categorical(values, dtype=dtype))


def _write_custom_pipeline_yaml(
    tmp_path: Path,
    filename: str,
    split_section: dict[str, object],
) -> Path:
    base_yaml = find_project_root() / "configs" / "pipeline.yaml"
    raw_cfg = yaml.safe_load(base_yaml.read_text(encoding="utf-8"))
    raw_cfg["split"] = split_section
    out_path = tmp_path / filename
    out_path.write_text(yaml.safe_dump(raw_cfg, sort_keys=False), encoding="utf-8")
    return out_path


@pytest.fixture
def real_config() -> PipelineConfig:
    """Return the validated repository PipelineConfig."""
    return load_config()


@pytest.fixture
def make_valid_daily_df() -> Callable[[int], pd.DataFrame]:
    """Return a factory constructing valid n-row audited daily DataFrames."""

    def _factory(n: int) -> pd.DataFrame:
        if n < 1:
            raise ValueError(f"n must be >= 1, got {n}")
        dates = pd.date_range("2011-01-01", periods=n, freq="D").as_unit("ns")
        idx = np.arange(n, dtype=np.int64)
        casual = np.arange(100, 100 + n, dtype=np.int64)
        registered = np.arange(500, 500 + n, dtype=np.int64)
        cnt = casual + registered
        weather_scale = np.linspace(0.1, 0.9, n, dtype=np.float64)

        df = pd.DataFrame(
            {
                "dteday": pd.Series(dates, dtype="datetime64[ns]"),
                "season": _cat_series(
                    ((dates.month.to_numpy(dtype=np.int64) - 1) // 3) + 1,
                    (1, 2, 3, 4),
                    ordered=False,
                ),
                "yr": _cat_series(
                    (dates.year.to_numpy(dtype=np.int64) - 2011) % 2,
                    (0, 1),
                    ordered=False,
                ),
                "mnth": _cat_series(
                    dates.month.to_numpy(dtype=np.int64),
                    tuple(range(1, 13)),
                    ordered=False,
                ),
                "holiday": _cat_series(
                    np.zeros(n, dtype=np.int64),
                    (0, 1),
                    ordered=False,
                ),
                "weekday": _cat_series(
                    (dates.dayofweek.to_numpy(dtype=np.int64) + 1) % 7,
                    tuple(range(7)),
                    ordered=False,
                ),
                "workingday": _cat_series(
                    (idx % 2).astype(np.int64),
                    (0, 1),
                    ordered=False,
                ),
                "weathersit": _cat_series(
                    (1 + (idx % 3)).astype(np.int64),
                    (1, 2, 3, 4),
                    ordered=True,
                ),
                "temp": weather_scale,
                "atemp": np.clip(weather_scale + 0.02, 0.0, 1.0),
                "hum": np.clip(weather_scale * 0.8 + 0.1, 0.0, 1.0),
                "windspeed": np.clip(1.0 - weather_scale, 0.0, 1.0),
                "casual": casual,
                "registered": registered,
                "cnt": cnt,
            }
        )
        return validate_day_data(df)

    return _factory


def test_chronological_split_731_days_boundaries(real_config: PipelineConfig) -> None:
    df = load_and_audit_day(real_config)
    result: SplitResult = chronological_split(df, real_config)

    assert (len(result.train), len(result.val), len(result.test)) == (512, 109, 110)
    assert len(result.train) + len(result.val) + len(result.test) == 731

    assert result.train["dteday"].min() == pd.Timestamp("2011-01-01")
    assert result.train["dteday"].max() == pd.Timestamp("2012-05-26")
    assert result.val["dteday"].min() == pd.Timestamp("2012-05-27")
    assert result.val["dteday"].max() == pd.Timestamp("2012-09-12")
    assert result.test["dteday"].min() == pd.Timestamp("2012-09-13")
    assert result.test["dteday"].max() == pd.Timestamp("2012-12-31")

    summary = result.summary()
    assert list(summary.columns) == [
        "split",
        "n_days",
        "start_date",
        "end_date",
        "row_start",
        "row_end",
    ]
    assert list(summary["split"]) == ["train", "val", "test"]
    assert list(summary["n_days"]) == [512, 109, 110]
    assert list(summary["start_date"]) == [
        pd.Timestamp("2011-01-01"),
        pd.Timestamp("2012-05-27"),
        pd.Timestamp("2012-09-13"),
    ]
    assert list(summary["end_date"]) == [
        pd.Timestamp("2012-05-26"),
        pd.Timestamp("2012-09-12"),
        pd.Timestamp("2012-12-31"),
    ]
    assert list(summary["row_start"]) == [0, 512, 621]
    assert list(summary["row_end"]) == [511, 620, 730]


def test_split_preserves_temporal_contiguity_and_dtypes(
    real_config: PipelineConfig,
) -> None:
    source = load_and_audit_day(real_config)
    result = chronological_split(source, real_config)

    assert result.train["dteday"].max() < result.val["dteday"].min()
    assert result.val["dteday"].max() < result.test["dteday"].min()
    assert (
        result.train["dteday"].max() + pd.Timedelta(days=1)
        == result.val["dteday"].min()
    )
    assert (
        result.val["dteday"].min() - pd.Timedelta(days=1)
        == result.train["dteday"].max()
    )
    assert (
        result.val["dteday"].max() + pd.Timedelta(days=1)
        == result.test["dteday"].min()
    )
    assert (
        result.test["dteday"].min() - pd.Timedelta(days=1)
        == result.val["dteday"].max()
    )

    train_dates = set(result.train["dteday"])
    val_dates = set(result.val["dteday"])
    test_dates = set(result.test["dteday"])
    assert not (train_dates & val_dates)
    assert not (val_dates & test_dates)
    assert not (train_dates & test_dates)

    for col in source.columns:
        expected_dtype = source[col].dtype
        assert result.train[col].dtype == expected_dtype
        assert result.val[col].dtype == expected_dtype
        assert result.test[col].dtype == expected_dtype
        if isinstance(expected_dtype, pd.CategoricalDtype):
            for part in (result.train, result.val, result.test):
                part_dtype = part[col].dtype
                assert isinstance(part_dtype, pd.CategoricalDtype)
                assert part_dtype.categories.dtype == expected_dtype.categories.dtype
                assert list(part_dtype.categories) == list(expected_dtype.categories)
                assert bool(part_dtype.ordered) is bool(expected_dtype.ordered)


def test_split_reads_ratios_from_yaml_not_hardcoded(
    tmp_path: Path,
    make_valid_daily_df: Callable[[int], pd.DataFrame],
) -> None:
    custom_yaml = _write_custom_pipeline_yaml(
        tmp_path,
        "custom_60_20_20.yaml",
        {
            "train_ratio": 0.60,
            "val_ratio": 0.20,
            "test_ratio": 0.20,
            "rounding_strategy": "cumulative",
        },
    )
    cfg = load_config(custom_yaml)
    df = make_valid_daily_df(100)
    result = chronological_split(df, cfg)

    sizes = (len(result.train), len(result.val), len(result.test))
    assert sizes == (60, 20, 20)
    assert sizes != (70, 15, 15)


def test_split_returns_isolated_copies_and_is_reproducible(
    real_config: PipelineConfig,
    make_valid_daily_df: Callable[[int], pd.DataFrame],
) -> None:
    source_df = make_valid_daily_df(20)
    source_snapshot = source_df.copy(deep=True)

    r1 = chronological_split(source_df, real_config)
    r2 = chronological_split(source_df, real_config)

    pd.testing.assert_frame_equal(r1.train, r2.train)
    pd.testing.assert_frame_equal(r1.val, r2.val)
    pd.testing.assert_frame_equal(r1.test, r2.test)

    val_snapshot = r1.val.copy(deep=True)
    test_snapshot = r1.test.copy(deep=True)
    r1.train.iloc[0, -1] = 999999

    pd.testing.assert_frame_equal(source_df, source_snapshot)
    pd.testing.assert_frame_equal(r1.val, val_snapshot)
    pd.testing.assert_frame_equal(r1.test, test_snapshot)
    pd.testing.assert_frame_equal(
        r2.train,
        chronological_split(source_snapshot, real_config).train,
    )


def test_config_rejects_invalid_split_ratios(tmp_path: Path) -> None:
    invalid_cases: list[tuple[str, dict[str, object], str]] = [
        (
            "bad_sum.yaml",
            {
                "train_ratio": 0.70,
                "val_ratio": 0.15,
                "test_ratio": 0.20,
                "rounding_strategy": "cumulative",
            },
            r"Split ratios must sum to 1\.0",
        ),
        (
            "zero_ratio.yaml",
            {
                "train_ratio": 0.0,
                "val_ratio": 0.50,
                "test_ratio": 0.50,
                "rounding_strategy": "cumulative",
            },
            r"strictly between 0 and 1",
        ),
        (
            "negative_ratio.yaml",
            {
                "train_ratio": -0.10,
                "val_ratio": 0.60,
                "test_ratio": 0.50,
                "rounding_strategy": "cumulative",
            },
            r"strictly between 0 and 1",
        ),
        (
            "ge_one_ratio.yaml",
            {
                "train_ratio": 1.0,
                "val_ratio": 0.0,
                "test_ratio": 0.0,
                "rounding_strategy": "cumulative",
            },
            r"strictly between 0 and 1",
        ),
        (
            "str_ratio.yaml",
            {
                "train_ratio": "0.70",
                "val_ratio": 0.15,
                "test_ratio": 0.15,
                "rounding_strategy": "cumulative",
            },
            r"must be a finite number, got str",
        ),
        (
            "bool_ratio.yaml",
            {
                "train_ratio": True,
                "val_ratio": 0.15,
                "test_ratio": 0.15,
                "rounding_strategy": "cumulative",
            },
            r"must be a finite number, got bool",
        ),
        (
            "bad_strategy.yaml",
            {
                "train_ratio": 0.70,
                "val_ratio": 0.15,
                "test_ratio": 0.15,
                "rounding_strategy": "floor",
            },
            r"Unsupported split\.rounding_strategy",
        ),
    ]

    for filename, split_sec, match_pattern in invalid_cases:
        cfg_path = _write_custom_pipeline_yaml(tmp_path, filename, split_sec)
        with pytest.raises(ValueError, match=match_pattern):
            load_config(cfg_path)


def test_config_handles_float_precision_ratios(tmp_path: Path) -> None:
    assert 0.70 + 0.20 + 0.10 != 1.0
    cfg_path = _write_custom_pipeline_yaml(
        tmp_path,
        "float_precision.yaml",
        {
            "train_ratio": 0.70,
            "val_ratio": 0.20,
            "test_ratio": 0.10,
            "rounding_strategy": "cumulative",
        },
    )
    cfg = load_config(cfg_path)
    assert (cfg.split.train_ratio, cfg.split.val_ratio, cfg.split.test_ratio) == (
        0.7,
        0.2,
        0.1,
    )


def test_split_rejects_unsorted_or_gapped_dataframe(
    real_config: PipelineConfig,
    make_valid_daily_df: Callable[[int], pd.DataFrame],
) -> None:
    base_df = make_valid_daily_df(20)

    shuffled_df = base_df.copy()
    shuffled_df.loc[[2, 3], "dteday"] = shuffled_df.loc[[3, 2], "dteday"].to_numpy()

    with pytest.raises(pa.errors.SchemaError, match=r"contiguous_daily_sequence"):
        chronological_split(shuffled_df, real_config, validate_input=True)
    with pytest.raises(ValueError, match=r"strictly increasing"):
        chronological_split(shuffled_df, real_config, validate_input=False)

    gapped_df = base_df.drop(index=10).reset_index(drop=True)

    with pytest.raises(pa.errors.SchemaError, match=r"contiguous_daily_sequence"):
        chronological_split(gapped_df, real_config, validate_input=True)
    with pytest.raises(ValueError, match=r"contiguous 1-day step"):
        chronological_split(gapped_df, real_config, validate_input=False)


def test_split_rejects_empty_partition_on_tiny_dataset(
    real_config: PipelineConfig,
    make_valid_daily_df: Callable[[int], pd.DataFrame],
) -> None:
    df_2 = make_valid_daily_df(2)
    with pytest.raises(ValueError, match=r"n_rows must be at least 3"):
        chronological_split(df_2, real_config)

    df_4 = make_valid_daily_df(4)
    with pytest.raises(ValueError, match=r"Split sizes must all be positive"):
        chronological_split(df_4, real_config)


def test_compute_split_sizes_rounding_edge_cases(
    real_config: PipelineConfig,
) -> None:
    assert compute_split_sizes(731, real_config.split) == (512, 109, 110)
    assert compute_split_sizes(100, real_config.split) == (70, 15, 15)
    assert compute_split_sizes(10, real_config.split) == (7, 1, 2)

    for bad_bool in (True, False):
        with pytest.raises(ValueError, match=r"n_rows must be an integer \(not bool\)"):
            compute_split_sizes(bad_bool, real_config.split)

    for small_n in (0, 1, 2, -5):
        with pytest.raises(ValueError, match=r"n_rows must be at least 3"):
            compute_split_sizes(small_n, real_config.split)
