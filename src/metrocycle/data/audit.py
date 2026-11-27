"""Data loading, strict type coercion, and Pandera auditing for MetroCycle."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import numpy as np
import pandas as pd
import pandera.pandas as pa

from metrocycle.config import DataContractConfig, PipelineConfig, load_config

__all__ = [
    "DAY_SCHEMA",
    "apply_day_dtypes",
    "build_day_schema",
    "load_and_audit_day",
    "load_raw_day",
    "validate_day_data",
]

_INT64_MIN_FLOAT = float(np.iinfo(np.int64).min)
_INT64_EXCLUSIVE_MAX_FLOAT = 9223372036854775808.0  # 2**63


def _default_data_contract() -> DataContractConfig:
    """Return the default daily data contract matching ``configs/pipeline.yaml``."""
    return DataContractConfig(
        date_column="dteday",
        date_format="%d-%m-%Y",
        drop_columns=("instant",),
        target_column="cnt",
        count_columns=("casual", "registered", "cnt"),
        continuous_columns=("temp", "atemp", "hum", "windspeed"),
        categorical_domains={
            "season": (1, 2, 3, 4),
            "yr": (0, 1),
            "mnth": (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12),
            "holiday": (0, 1),
            "weekday": (0, 1, 2, 3, 4, 5, 6),
            "workingday": (0, 1),
        },
        ordered_categorical_domains={
            "weathersit": (1, 2, 3, 4),
        },
    )


def _is_contiguous_daily_datetime_ns(series: pd.Series) -> bool:
    if series.dtype != np.dtype("datetime64[ns]"):
        return False
    if len(series) <= 1:
        return True
    return bool((series.diff().iloc[1:] == pd.Timedelta(days=1)).all())


def _is_exact_float64(series: pd.Series) -> bool:
    return series.dtype == np.dtype("float64")


def _is_finite_float64(series: pd.Series) -> bool:
    if series.dtype != np.dtype("float64"):
        return False
    return bool(np.isfinite(series.dropna()).all())


def _is_exact_int64(series: pd.Series) -> bool:
    return series.dtype == np.dtype("int64")


def _categorical_column(domain: Sequence[int], *, ordered: bool) -> pa.Column:
    expected_categories = list(domain)
    dtype = pd.CategoricalDtype(categories=expected_categories, ordered=ordered)

    def _has_exact_categorical_contract(series: pd.Series) -> bool:
        series_dtype = series.dtype
        return (
            isinstance(series_dtype, pd.CategoricalDtype)
            and series_dtype.categories.dtype == np.dtype("int64")
            and list(series_dtype.categories) == expected_categories
            and bool(series_dtype.ordered) == ordered
        )

    return pa.Column(
        dtype,
        nullable=False,
        coerce=False,
        checks=[
            pa.Check(
                _has_exact_categorical_contract,
                name="exact_categorical_contract",
                error=(
                    f"expected CategoricalDtype(categories={expected_categories}, "
                    f"ordered={ordered})"
                ),
            )
        ],
    )


def build_day_schema(
    data_cfg: DataContractConfig | None = None,
) -> pa.DataFrameSchema:
    """Build the strict Pandera schema for the audited daily dataset."""
    cfg = _default_data_contract() if data_cfg is None else data_cfg

    columns: dict[str, pa.Column] = {
        cfg.date_column: pa.Column(
            "datetime64[ns]",
            nullable=False,
            unique=True,
            coerce=False,
            checks=[
                pa.Check(
                    lambda s: s.dtype == np.dtype("datetime64[ns]"),
                    name="datetime64_ns_dtype",
                    error=f"column {cfg.date_column!r} must have dtype datetime64[ns]",
                ),
                pa.Check(
                    _is_contiguous_daily_datetime_ns,
                    name="contiguous_daily_sequence",
                    error=(
                        f"column {cfg.date_column!r} must be strictly monotonically "
                        "increasing with contiguous 1-day spacing"
                    ),
                ),
            ],
        )
    }

    for col_name, domain in cfg.categorical_domains.items():
        columns[col_name] = _categorical_column(domain, ordered=False)

    for col_name, domain in cfg.ordered_categorical_domains.items():
        columns[col_name] = _categorical_column(domain, ordered=True)

    for col_name in cfg.continuous_columns:
        columns[col_name] = pa.Column(
            "float64",
            nullable=False,
            coerce=False,
            checks=[
                pa.Check(
                    _is_exact_float64,
                    name="exact_float64_dtype",
                    error=f"column {col_name!r} must have dtype float64",
                ),
                pa.Check(
                    _is_finite_float64,
                    name="finite_float64",
                    error=f"column {col_name!r} must contain only finite float64 values",
                ),
                pa.Check.in_range(0.0, 1.0),
            ],
        )

    for col_name in cfg.count_columns:
        columns[col_name] = pa.Column(
            "int64",
            nullable=False,
            coerce=False,
            checks=[
                pa.Check(
                    _is_exact_int64,
                    name="exact_int64_dtype",
                    error=f"column {col_name!r} must have dtype int64",
                ),
                pa.Check.ge(0),
            ],
        )

    target_col = cfg.target_column
    component_cols = tuple(col for col in cfg.count_columns if col != target_col)

    frame_checks: list[pa.Check] = [
        pa.Check(
            lambda frame: len(frame) >= 1,
            name="non_empty_dataframe",
            error="audited dataset must contain at least one row",
        )
    ]

    if component_cols:

        def _check_target_identity(frame: pd.DataFrame) -> bool:
            required = (target_col, *component_cols)
            if any(col not in frame.columns for col in required):
                return False
            if frame.empty:
                return False
            if not all(frame[col].dtype == np.dtype("int64") for col in required):
                return False
            expected = frame[list(component_cols)].sum(axis=1)
            return bool((frame[target_col] == expected).all())

        joined_components = " + ".join(component_cols)
        frame_checks.append(
            pa.Check(
                _check_target_identity,
                name="target_count_identity",
                error=f"{target_col} must equal {joined_components} on every row",
            )
        )

    return pa.DataFrameSchema(
        columns=columns,
        checks=frame_checks,
        strict=True,
        coerce=False,
    )


DAY_SCHEMA: pa.DataFrameSchema = build_day_schema()


def load_raw_day(csv_path: Path | str, date_column: str = "dteday") -> pd.DataFrame:
    """Load raw daily bike-sharing CSV with ``date_column`` kept as string."""
    if not isinstance(date_column, str) or not date_column.strip():
        raise ValueError(
            f"date_column must be a non-empty string, got {date_column!r}"
        )

    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Raw dataset CSV not found: {path}")
    if not path.is_file():
        raise ValueError(f"Raw dataset path is not a file: {path}")

    df = pd.read_csv(path, dtype={date_column: "string"})
    if date_column not in df.columns:
        raise ValueError(
            f"Expected date column {date_column!r} not found in {path}; "
            f"found columns {list(df.columns)}"
        )
    return df


def _parse_strict_date_series(
    series: pd.Series,
    *,
    col_name: str,
    date_format: str,
) -> pd.Series:
    if series.isna().any():
        raise ValueError(f"Column {col_name!r} must not contain null values")
    if pd.api.types.is_bool_dtype(series.dtype):
        raise ValueError(
            f"Column {col_name!r} must contain date strings matching {date_format!r}, "
            "got boolean dtype"
        )
    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        if isinstance(series.dtype, pd.DatetimeTZDtype):
            raise ValueError(f"Column {col_name!r} must be timezone-naive")
        return series.dt.as_unit("ns")
    if not (isinstance(series.dtype, pd.StringDtype) or series.dtype == object):
        raise ValueError(
            f"Column {col_name!r} must contain date strings matching {date_format!r}, "
            f"got dtype {series.dtype}"
        )
    if series.dtype == object and not all(isinstance(val, str) for val in series):
        raise ValueError(
            f"Column {col_name!r} must contain only string values matching {date_format!r}"
        )
    try:
        parsed = pd.to_datetime(series, format=date_format, errors="raise")
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Failed to parse column {col_name!r} with strict format {date_format!r}: {exc}"
        ) from exc
    if parsed.isna().any():
        raise ValueError(f"Column {col_name!r} produced null values after date parsing")
    return parsed.dt.as_unit("ns")


def _extract_validated_numeric(series: pd.Series, col_name: str) -> pd.Series:
    if series.isna().any():
        raise ValueError(f"Column {col_name!r} must not contain null values")
    if pd.api.types.is_bool_dtype(series.dtype):
        raise ValueError(f"Column {col_name!r} must not have boolean dtype")

    if isinstance(series.dtype, pd.CategoricalDtype):
        cat_dtype = series.dtype.categories.dtype
        if pd.api.types.is_bool_dtype(cat_dtype) or not pd.api.types.is_numeric_dtype(
            cat_dtype
        ):
            raise ValueError(
                f"Column {col_name!r} has non-numeric categorical dtype {series.dtype}"
            )
        series = series.astype(cat_dtype)

    if pd.api.types.is_complex_dtype(series.dtype):
        raise ValueError(f"Column {col_name!r} must not have complex dtype")
    if pd.api.types.is_numeric_dtype(series.dtype):
        return series
    if isinstance(series.dtype, pd.StringDtype):
        raise ValueError(
            f"Column {col_name!r} must be numeric, got string dtype {series.dtype}"
        )
    if series.dtype == object:
        values = series.tolist()
        if not all(
            isinstance(val, (int, float, np.integer, np.floating))
            and not isinstance(val, (bool, np.bool_))
            for val in values
        ):
            raise ValueError(
                f"Column {col_name!r} must contain only numeric values, "
                "got non-numeric object entries"
            )
        if all(isinstance(val, (int, np.integer)) for val in values):
            try:
                return pd.Series(
                    values, index=series.index, name=series.name, dtype="int64"
                )
            except OverflowError as exc:
                raise ValueError(
                    f"Column {col_name!r} contains integers exceeding int64 range"
                ) from exc
        return pd.Series(
            values, index=series.index, name=series.name, dtype="float64"
        )

    raise ValueError(
        f"Column {col_name!r} must be numeric, got unsupported dtype {series.dtype}"
    )


def _coerce_strict_int_series(series: pd.Series, col_name: str) -> pd.Series:
    numeric = _extract_validated_numeric(series, col_name)
    if pd.api.types.is_integer_dtype(numeric.dtype):
        if (
            numeric.dtype == np.dtype("uint64")
            and (numeric > np.iinfo(np.int64).max).any()
        ):
            raise ValueError(
                f"Column {col_name!r} contains integers exceeding int64 range"
            )
        return numeric.astype("int64")

    arr = numeric.to_numpy(dtype="float64")
    if not np.isfinite(arr).all():
        raise ValueError(f"Column {col_name!r} must contain only finite values")
    if not np.equal(np.floor(arr), arr).all():
        raise ValueError(
            f"Column {col_name!r} must contain only whole integer values without fractions"
        )
    if ((arr < _INT64_MIN_FLOAT) | (arr >= _INT64_EXCLUSIVE_MAX_FLOAT)).any():
        raise ValueError(f"Column {col_name!r} contains values outside int64 range")
    return pd.Series(arr.astype("int64"), index=series.index, name=series.name)


def _coerce_categorical_series(
    series: pd.Series,
    col_name: str,
    domain: Sequence[int],
    *,
    ordered: bool,
) -> pd.Series:
    int_series = _coerce_strict_int_series(series, col_name)
    allowed = set(domain)
    observed = set(int_series.tolist())
    unexpected = sorted(observed - allowed)
    if unexpected:
        raise ValueError(
            f"Column {col_name!r} contains out-of-domain value(s) {unexpected}; "
            f"allowed domain is {list(domain)}"
        )
    cat_dtype = pd.CategoricalDtype(categories=list(domain), ordered=ordered)
    return pd.Series(
        pd.Categorical(int_series, dtype=cat_dtype),
        index=series.index,
        name=series.name,
    )


def _coerce_float_series(series: pd.Series, col_name: str) -> pd.Series:
    numeric = _extract_validated_numeric(series, col_name)
    return numeric.astype("float64")


def apply_day_dtypes(
    df: pd.DataFrame,
    data_cfg: DataContractConfig | None = None,
) -> pd.DataFrame:
    """Apply strict date, categorical, float64, and int64 types without mutating input."""
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"expected pd.DataFrame, got {type(df).__name__}")

    cfg = _default_data_contract() if data_cfg is None else data_cfg

    required_columns = (
        cfg.date_column,
        *cfg.count_columns,
        *cfg.continuous_columns,
        *cfg.categorical_domains.keys(),
        *cfg.ordered_categorical_domains.keys(),
    )
    missing = [col for col in required_columns if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {missing}")

    result = df.copy()
    cols_to_drop = [col for col in cfg.drop_columns if col in result.columns]
    if cols_to_drop:
        result = result.drop(columns=cols_to_drop)

    result[cfg.date_column] = _parse_strict_date_series(
        result[cfg.date_column],
        col_name=cfg.date_column,
        date_format=cfg.date_format,
    )

    for col_name, domain in cfg.categorical_domains.items():
        result[col_name] = _coerce_categorical_series(
            result[col_name], col_name, domain, ordered=False
        )

    for col_name, domain in cfg.ordered_categorical_domains.items():
        result[col_name] = _coerce_categorical_series(
            result[col_name], col_name, domain, ordered=True
        )

    for col_name in cfg.continuous_columns:
        result[col_name] = _coerce_float_series(result[col_name], col_name)

    for col_name in cfg.count_columns:
        result[col_name] = _coerce_strict_int_series(result[col_name], col_name)

    return result.sort_values(by=cfg.date_column, kind="mergesort").reset_index(
        drop=True
    )


def validate_day_data(
    df: pd.DataFrame,
    schema: pa.DataFrameSchema | None = None,
) -> pd.DataFrame:
    """Validate an audited daily DataFrame against ``schema`` without sorting or coercion."""
    active_schema = DAY_SCHEMA if schema is None else schema
    try:
        return active_schema.validate(df, lazy=False)
    except pa.errors.SchemaErrors as exc:
        errors = exc.schema_errors
        if len(errors) == 1:
            first = errors[0]
            raise pa.errors.SchemaError(
                schema=first.schema if first.schema is not None else exc.schema,
                data=first.data if first.data is not None else exc.data,
                message=str(first),
                failure_cases=first.failure_cases,
                check=first.check,
                check_index=first.check_index,
                check_output=first.check_output,
                parser=first.parser,
                parser_index=first.parser_index,
                parser_output=first.parser_output,
                reason_code=first.reason_code,
                column_name=first.column_name,
            ) from exc

        message = "; ".join(str(err) for err in errors) if errors else str(exc)
        first = errors[0] if errors else None
        raise pa.errors.SchemaError(
            schema=exc.schema,
            data=exc.data,
            message=message,
            failure_cases=exc.failure_cases,
            check=first.check if first is not None else None,
            reason_code=first.reason_code if first is not None else None,
            column_name=first.column_name if first is not None else None,
        ) from exc


def load_and_audit_day(config: PipelineConfig | None = None) -> pd.DataFrame:
    """Load, type-coerce, and schema-validate the daily MetroCycle dataset."""
    cfg = load_config() if config is None else config
    raw_df = load_raw_day(cfg.paths.raw_day_csv, date_column=cfg.data.date_column)
    clean_df = apply_day_dtypes(raw_df, data_cfg=cfg.data)
    schema = build_day_schema(data_cfg=cfg.data)
    return validate_day_data(clean_df, schema=schema)
