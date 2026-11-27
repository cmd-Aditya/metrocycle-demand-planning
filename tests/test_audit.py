"""Contract tests for daily dataset loading, strict coercion, and Pandera auditing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pandera.pandas as pa
import pytest

from metrocycle.config import load_config
from metrocycle.data import (
    apply_day_dtypes,
    load_and_audit_day,
    load_raw_day,
    validate_day_data,
)


@pytest.fixture
def valid_raw_df() -> pd.DataFrame:
    """Return a synthetic raw CSV-shaped daily DataFrame with ambiguous DD-MM-YYYY dates."""
    return pd.DataFrame(
        {
            "instant": [1, 2, 3, 4, 5, 6],
            "dteday": pd.Series(
                [
                    "01-01-2011",
                    "02-01-2011",
                    "03-01-2011",
                    "04-01-2011",
                    "05-01-2011",
                    "06-01-2011",
                ],
                dtype="string",
            ),
            "season": [1, 1, 1, 1, 1, 1],
            "yr": [0, 0, 0, 0, 0, 0],
            "mnth": [1, 1, 1, 1, 1, 1],
            "holiday": [0, 0, 0, 0, 0, 0],
            "weekday": [6, 0, 1, 2, 3, 4],
            "workingday": [0, 0, 1, 1, 1, 1],
            "weathersit": [2, 2, 1, 1, 1, 1],
            "temp": [0.34, 0.36, 0.20, 0.20, 0.23, 0.21],
            "atemp": [0.36, 0.35, 0.19, 0.21, 0.23, 0.23],
            "hum": [0.80, 0.70, 0.44, 0.59, 0.44, 0.52],
            "windspeed": [0.16, 0.25, 0.25, 0.16, 0.19, 0.09],
            "casual": [331, 131, 120, 108, 82, 88],
            "registered": [654, 670, 1229, 1454, 1518, 1518],
            "cnt": [985, 801, 1349, 1562, 1600, 1606],
        }
    )


@pytest.fixture
def valid_clean_df(valid_raw_df: pd.DataFrame) -> pd.DataFrame:
    """Return a clean, schema-validated DataFrame derived from ``valid_raw_df``."""
    return validate_day_data(apply_day_dtypes(valid_raw_df))


def test_load_and_audit_real_day_dataset() -> None:
    cfg = load_config()
    df = load_and_audit_day(cfg)

    assert df.shape == (731, 15)
    assert "instant" not in df.columns
    assert df["dteday"].dtype == np.dtype("datetime64[ns]")
    assert df["dteday"].min() == pd.Timestamp("2011-01-01")
    assert df["dteday"].max() == pd.Timestamp("2012-12-31")
    assert df["dteday"].is_monotonic_increasing
    assert bool((df["dteday"].diff().iloc[1:] == pd.Timedelta(days=1)).all())

    categorical_cols = [
        col for col in df.columns if isinstance(df[col].dtype, pd.CategoricalDtype)
    ]
    assert len(categorical_cols) == 7

    weathersit_dtype = df["weathersit"].dtype
    assert isinstance(weathersit_dtype, pd.CategoricalDtype)
    assert weathersit_dtype.ordered is True
    assert list(weathersit_dtype.categories) == [1, 2, 3, 4]

    for col in ("temp", "atemp", "hum", "windspeed"):
        assert df[col].dtype == np.dtype("float64")
        assert bool(np.isfinite(df[col]).all())
        assert bool(((df[col] >= 0.0) & (df[col] <= 1.0)).all())

    for col in ("casual", "registered", "cnt"):
        assert df[col].dtype == np.dtype("int64")
        assert bool((df[col] >= 0).all())

    assert bool((df["cnt"] == df["casual"] + df["registered"]).all())


def test_dd_mm_yyyy_parsing_not_mm_dd_yyyy(valid_raw_df: pd.DataFrame) -> None:
    clean = apply_day_dtypes(valid_raw_df)

    assert clean["dteday"].dtype == np.dtype("datetime64[ns]")
    assert clean.loc[2, "dteday"] == pd.Timestamp("2011-01-03")
    assert clean.loc[2, "dteday"] != pd.Timestamp("2011-03-01")


def test_apply_day_dtypes_sorts_unsorted_raw_input(
    valid_raw_df: pd.DataFrame,
) -> None:
    shuffled = valid_raw_df.iloc[[4, 1, 5, 0, 3, 2]].copy()

    clean = apply_day_dtypes(shuffled)
    validated = validate_day_data(clean)

    assert "instant" in shuffled.columns
    assert isinstance(shuffled["dteday"].dtype, pd.StringDtype)
    assert validated["dteday"].is_monotonic_increasing
    assert list(validated.index) == list(range(len(valid_raw_df)))
    assert validated.equals(apply_day_dtypes(valid_raw_df))


def test_schema_rejects_string_dteday(valid_clean_df: pd.DataFrame) -> None:
    df_str = valid_clean_df.copy()
    df_str["dteday"] = df_str["dteday"].dt.strftime("%d-%m-%Y").astype("string")

    with pytest.raises(
        pa.errors.SchemaError,
        match=r"expected series 'dteday' to have type datetime64\[ns\], got string",
    ):
        validate_day_data(df_str)

    df_us = valid_clean_df.copy()
    df_us["dteday"] = df_us["dteday"].dt.as_unit("us")

    with pytest.raises(
        pa.errors.SchemaError,
        match=r"datetime64_ns_dtype: column 'dteday' must have dtype datetime64\[ns\]",
    ):
        validate_day_data(df_us)


def test_schema_rejects_unsorted_dteday(valid_clean_df: pd.DataFrame) -> None:
    df = valid_clean_df.copy()
    df.loc[[0, 1], "dteday"] = df.loc[[1, 0], "dteday"].to_numpy()

    with pytest.raises(
        pa.errors.SchemaError,
        match=r"contiguous_daily_sequence.*monotonically increasing",
    ):
        validate_day_data(df)


def test_schema_rejects_duplicate_dteday(valid_clean_df: pd.DataFrame) -> None:
    df = valid_clean_df.copy()
    df.loc[1, "dteday"] = df.loc[0, "dteday"]

    with pytest.raises(
        pa.errors.SchemaError,
        match=r"series 'dteday' contains duplicate values",
    ):
        validate_day_data(df)


def test_schema_rejects_missing_calendar_day_gap(
    valid_clean_df: pd.DataFrame,
) -> None:
    df = valid_clean_df.drop(index=2).reset_index(drop=True)

    with pytest.raises(
        pa.errors.SchemaError,
        match=r"contiguous_daily_sequence.*contiguous 1-day spacing",
    ):
        validate_day_data(df)


def test_schema_rejects_target_identity_mismatch(
    valid_clean_df: pd.DataFrame,
) -> None:
    df = valid_clean_df.copy()
    df.loc[0, "cnt"] = df.loc[0, "casual"] + df.loc[0, "registered"] + 1

    with pytest.raises(
        pa.errors.SchemaError,
        match=r"target_count_identity: cnt must equal casual \+ registered on every row",
    ):
        validate_day_data(df)


@pytest.mark.parametrize(
    "col",
    ["season", "weathersit", "weekday", "mnth", "yr", "holiday", "workingday"],
)
@pytest.mark.parametrize("dtype", ["int64", "float64"])
def test_schema_rejects_numeric_or_float_categoricals(
    valid_clean_df: pd.DataFrame,
    col: str,
    dtype: str,
) -> None:
    df = valid_clean_df.copy()
    df[col] = df[col].astype(dtype)

    with pytest.raises(
        pa.errors.SchemaError,
        match=rf"expected series '{col}' to have type category, got {dtype}",
    ):
        validate_day_data(df)


def test_schema_rejects_unordered_weathersit(valid_clean_df: pd.DataFrame) -> None:
    df = valid_clean_df.copy()
    df["weathersit"] = pd.Categorical(
        df["weathersit"].astype("int64"),
        categories=[1, 2, 3, 4],
        ordered=False,
    )

    with pytest.raises(
        pa.errors.SchemaError,
        match=r"series 'weathersit'.*ordered=True.*ordered=False",
    ):
        validate_day_data(df)


@pytest.mark.parametrize(
    ("col", "bad_val"),
    [
        ("season", 5),
        ("weathersit", 9),
        ("mnth", 13),
        ("weekday", 7),
        ("yr", 2),
        ("holiday", 2),
        ("workingday", -1),
    ],
)
def test_apply_dtypes_rejects_out_of_domain_category_without_silent_nan(
    valid_raw_df: pd.DataFrame,
    col: str,
    bad_val: int,
) -> None:
    df = valid_raw_df.copy()
    df.loc[0, col] = bad_val

    with pytest.raises(ValueError, match="out-of-domain") as exc_info:
        apply_day_dtypes(df)
    assert col in str(exc_info.value)


@pytest.mark.parametrize("extra_col", ["instant", "foo"])
def test_schema_rejects_instant_or_unexpected_columns(
    valid_clean_df: pd.DataFrame,
    extra_col: str,
) -> None:
    df = valid_clean_df.copy()
    df[extra_col] = 1

    with pytest.raises(pa.errors.SchemaError, match=extra_col):
        validate_day_data(df)


def test_schema_rejects_negative_counts(
    valid_clean_df: pd.DataFrame,
) -> None:
    df = valid_clean_df.copy()
    df.loc[0, "casual"] = -1
    df.loc[0, "registered"] = 10
    df.loc[0, "cnt"] = 9

    with pytest.raises(
        pa.errors.SchemaError,
        match=r"Column 'casual'.*greater_than_or_equal_to\(0\)",
    ):
        validate_day_data(df)


@pytest.mark.parametrize(
    ("col", "bad_val"),
    [
        ("temp", np.nan),
        ("dteday", pd.NaT),
    ],
)
def test_schema_rejects_nulls(
    valid_clean_df: pd.DataFrame,
    col: str,
    bad_val: object,
) -> None:
    df = valid_clean_df.copy()
    df.loc[0, col] = bad_val

    with pytest.raises(
        pa.errors.SchemaError,
        match=rf"non-nullable series '{col}' contains null values",
    ):
        validate_day_data(df)


@pytest.mark.parametrize(
    ("col", "bad_val"),
    [
        ("hum", 1.01),
        ("temp", -0.01),
        ("windspeed", np.inf),
        ("atemp", -np.inf),
    ],
)
def test_schema_rejects_out_of_range_or_inf_weather(
    valid_clean_df: pd.DataFrame,
    col: str,
    bad_val: float,
) -> None:
    df = valid_clean_df.copy()
    df.loc[0, col] = bad_val

    with pytest.raises(
        pa.errors.SchemaError,
        match=rf"Column '{col}'.*(in_range\(0\.0, 1\.0\)|finite_float64)",
    ):
        validate_day_data(df)


def test_apply_dtypes_rejects_fractional_counts_and_wrong_date_format(
    valid_raw_df: pd.DataFrame,
) -> None:
    df_frac = valid_raw_df.copy()
    df_frac["cnt"] = df_frac["cnt"].astype("float64")
    df_frac.loc[0, "cnt"] = 10.5
    with pytest.raises(
        ValueError,
        match=r"Column 'cnt' must contain only whole integer values without fractions",
    ):
        apply_day_dtypes(df_frac)

    df_iso_date = valid_raw_df.copy()
    df_iso_date.loc[0, "dteday"] = "2011-01-01"
    with pytest.raises(ValueError, match=r"strict format '%d-%m-%Y'"):
        apply_day_dtypes(df_iso_date)

    df_null_date = valid_raw_df.copy()
    df_null_date.loc[0, "dteday"] = pd.NA
    with pytest.raises(
        ValueError,
        match=r"Column 'dteday' must not contain null values",
    ):
        apply_day_dtypes(df_null_date)

    df_bool_cat = valid_raw_df.copy()
    df_bool_cat["holiday"] = True
    with pytest.raises(
        ValueError,
        match=r"Column 'holiday' must not have boolean dtype",
    ):
        apply_day_dtypes(df_bool_cat)


@pytest.mark.parametrize(
    "dtype_kind",
    ["Int64", "Int32", "int32", "Float64", "float32", "int32_category"],
)
def test_schema_rejects_nullable_and_non_64bit_dtypes(
    valid_clean_df: pd.DataFrame,
    dtype_kind: str,
) -> None:
    df = valid_clean_df.copy()
    if dtype_kind in ("Int64", "Int32"):
        df["casual"] = pd.array(df["casual"], dtype=dtype_kind)
    elif dtype_kind == "int32":
        df["casual"] = df["casual"].astype("int32")
    elif dtype_kind == "Float64":
        df["temp"] = pd.array(df["temp"], dtype="Float64")
    elif dtype_kind == "float32":
        df["temp"] = df["temp"].astype("float32")
    elif dtype_kind == "int32_category":
        int32_cat_dtype = pd.CategoricalDtype(
            categories=np.array([1, 2, 3, 4], dtype=np.int32),
            ordered=False,
        )
        df["season"] = pd.Series(
            pd.Categorical(df["season"].astype("int32"), dtype=int32_cat_dtype),
            index=df.index,
        )
    else:
        raise AssertionError(f"Unexpected dtype_kind: {dtype_kind!r}")

    with pytest.raises(
        pa.errors.SchemaError,
        match=(
            r"(exact_int64_dtype|exact_float64_dtype"
            r"|exact_categorical_contract|to have type (int64|float64))"
        ),
    ):
        validate_day_data(df)


@pytest.mark.parametrize(
    ("bad_val", "match_pattern"),
    [
        (
            1.5,
            r"Column 'season' must contain only whole integer values without fractions",
        ),
        ("1", r"Column 'season' must contain only numeric values"),
        (np.nan, r"Column 'season' must not contain null values"),
        (pd.NA, r"Column 'season' must not contain null values"),
        (True, r"Column 'season' must contain only numeric values"),
        (np.inf, r"Column 'season' must contain only finite values"),
    ],
)
def test_apply_dtypes_rejects_non_integer_category_inputs(
    valid_raw_df: pd.DataFrame,
    bad_val: object,
    match_pattern: str,
) -> None:
    df = valid_raw_df.copy()
    df["season"] = pd.Series([bad_val, 1, 1, 1, 1, 1], index=df.index)

    with pytest.raises(ValueError, match=match_pattern):
        apply_day_dtypes(df)


def test_load_raw_day_raises_on_missing_file(tmp_path: Path) -> None:
    missing_csv = tmp_path / "does_not_exist.csv"

    with pytest.raises(
        FileNotFoundError,
        match=r"Raw dataset CSV not found.*does_not_exist\.csv",
    ):
        load_raw_day(missing_csv)


def test_load_raw_day_raises_on_missing_required_column(
    tmp_path: Path,
    valid_raw_df: pd.DataFrame,
) -> None:
    csv_path = tmp_path / "missing_cnt.csv"
    valid_raw_df.drop(columns=["cnt"]).to_csv(csv_path, index=False)

    raw_df = load_raw_day(csv_path)

    with pytest.raises(ValueError, match="cnt"):
        apply_day_dtypes(raw_df)


def test_schema_rejects_empty_dataframe(valid_clean_df: pd.DataFrame) -> None:
    empty_df = valid_clean_df.iloc[:0].copy()

    with pytest.raises(
        pa.errors.SchemaError,
        match=r"non_empty_dataframe: audited dataset must contain at least one row",
    ):
        validate_day_data(empty_df)
