"""Leakage-free learned demand forecasters (Ridge and HGBR) for MetroCycle."""

from __future__ import annotations

import numbers
from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from metrocycle.config import (
    DataContractConfig,
    ModelsConfig,
    PipelineConfig,
    load_config,
)
from metrocycle.data.audit import _default_data_contract
from metrocycle.models.evaluate import _to_finite_float64_array

__all__ = [
    "LearnedForecaster",
    "build_lag_calendar_features",
    "fit_hist_gradient_boosting",
    "fit_ridge",
]


def _validate_non_empty_str(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string, got {value!r}")
    return value


def _normalize_calendar_features(calendar_features: object) -> tuple[str, ...]:
    if not isinstance(calendar_features, (tuple, list)):
        raise ValueError(
            "calendar_features must be a sequence of column names, "
            f"got {type(calendar_features).__name__}"
        )
    if not calendar_features:
        raise ValueError("calendar_features must not be empty")
    normalized = tuple(
        _validate_non_empty_str(col, f"calendar_features[{idx}]")
        for idx, col in enumerate(calendar_features)
    )
    if len(set(normalized)) != len(normalized):
        raise ValueError("calendar_features must not contain duplicate columns")
    return normalized


def _normalize_lag_steps(lag_steps: object) -> tuple[int, ...]:
    if not isinstance(lag_steps, (tuple, list)):
        raise ValueError(
            "lag_steps must be a sequence of positive integers, "
            f"got {type(lag_steps).__name__}"
        )
    if not lag_steps:
        raise ValueError("lag_steps must not be empty")
    normalized_list: list[int] = []
    for idx, step in enumerate(lag_steps):
        if (
            isinstance(step, (bool, np.bool_))
            or not isinstance(step, numbers.Integral)
            or int(step) < 1
        ):
            raise ValueError(
                f"lag_steps[{idx}] must be an integer >= 1 (not bool), "
                f"got {type(step).__name__}: {step!r}"
            )
        normalized_list.append(int(step))
    if len(set(normalized_list)) != len(normalized_list):
        raise ValueError("lag_steps must not contain duplicate values")
    return tuple(normalized_list)


def _normalize_categorical_domains(
    categorical_domains: object,
    calendar_features: tuple[str, ...],
    *,
    ordered_columns: frozenset[str] | None = None,
) -> tuple[Mapping[str, tuple[int, ...]], frozenset[str]]:
    if categorical_domains is None:
        contract = _default_data_contract()
        raw_domains: Mapping[str, object] = {
            **contract.categorical_domains,
            **contract.ordered_categorical_domains,
        }
        resolved_ordered = (
            frozenset(contract.ordered_categorical_domains.keys())
            if ordered_columns is None
            else ordered_columns
        )
    else:
        if not isinstance(categorical_domains, Mapping) or not categorical_domains:
            raise ValueError("categorical_domains must be a non-empty mapping")
        raw_domains = categorical_domains
        resolved_ordered = (
            frozenset() if ordered_columns is None else ordered_columns
        )

    normalized: dict[str, tuple[int, ...]] = {}
    for key, domain in raw_domains.items():
        col_name = _validate_non_empty_str(key, "categorical_domains key")
        if not isinstance(domain, (tuple, list)) or not domain:
            raise ValueError(
                f"categorical_domains[{col_name!r}] must be a non-empty "
                "sequence of integers"
            )
        validated_items: list[int] = []
        for item in domain:
            if isinstance(item, (bool, np.bool_)) or not isinstance(
                item, numbers.Integral
            ):
                raise ValueError(
                    f"categorical_domains[{col_name!r}] must contain only "
                    f"integers, got {type(item).__name__}: {item!r}"
                )
            validated_items.append(int(item))
        if len(set(validated_items)) != len(validated_items):
            raise ValueError(
                f"categorical_domains[{col_name!r}] must not contain duplicates"
            )
        normalized[col_name] = tuple(validated_items)

    missing_domains = [col for col in calendar_features if col not in normalized]
    if missing_domains:
        raise ValueError(
            f"Missing categorical domain(s) for calendar_features: {missing_domains}"
        )

    scoped = {col: normalized[col] for col in calendar_features}
    return MappingProxyType(scoped), resolved_ordered


def _validate_feature_spec(
    *,
    calendar_features: object,
    lag_steps: object,
    target_column: object,
    date_column: object,
) -> tuple[tuple[str, ...], tuple[int, ...], str, str]:
    norm_calendar = _normalize_calendar_features(calendar_features)
    norm_lags = _normalize_lag_steps(lag_steps)
    norm_target = _validate_non_empty_str(target_column, "target_column")
    norm_date = _validate_non_empty_str(date_column, "date_column")
    if norm_date == norm_target:
        raise ValueError(
            f"date_column and target_column must differ, both got {norm_date!r}"
        )
    lag_names = {f"lag_{lag}" for lag in norm_lags}
    reserved = {norm_date, norm_target} | lag_names
    overlap = sorted(set(norm_calendar) & reserved)
    if overlap:
        raise ValueError(
            "calendar_features must not overlap date_column, target_column, "
            f"or lag feature names; got {overlap}"
        )
    return norm_calendar, norm_lags, norm_target, norm_date


def _validate_contiguous_daily_dates(
    series: pd.Series,
    *,
    col_name: str,
    df_name: str,
) -> None:
    if isinstance(series.dtype, pd.DatetimeTZDtype) or (
        not pd.api.types.is_datetime64_any_dtype(series.dtype)
    ):
        raise ValueError(
            f"Column {col_name!r} in {df_name} must have timezone-naive "
            f"datetime64 dtype, got {series.dtype}"
        )
    if series.isna().any():
        raise ValueError(
            f"Column {col_name!r} in {df_name} must not contain null values"
        )
    if len(series) > 1:
        diffs = series.diff().iloc[1:]
        if (diffs <= pd.Timedelta(0)).any():
            raise ValueError(
                f"Column {col_name!r} in {df_name} must be strictly increasing "
                "(no unsorted or duplicate dates)"
            )
        if (diffs != pd.Timedelta(days=1)).any():
            raise ValueError(
                f"Column {col_name!r} in {df_name} must have contiguous 1-day "
                "spacing (no calendar gaps)"
            )


def _validate_dataframe_structure(df: object, df_name: str) -> pd.DataFrame:
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"{df_name} must be a pd.DataFrame, got {type(df).__name__}")
    if df.columns.duplicated().any():
        raise ValueError(f"{df_name} must not contain duplicate column names")
    if df.empty:
        raise ValueError(f"{df_name} must not be empty")
    return df


def _validate_dates_and_target(
    df: object,
    *,
    df_name: str,
    date_column: str,
    target_column: str,
    min_rows: int,
) -> pd.Series:
    frame = _validate_dataframe_structure(df, df_name)
    missing = [col for col in (date_column, target_column) if col not in frame.columns]
    if missing:
        raise ValueError(f"{df_name} is missing required column(s): {missing}")
    if len(frame) < min_rows:
        raise ValueError(
            f"{df_name} must contain at least {min_rows} rows, got {len(frame)}"
        )
    _validate_contiguous_daily_dates(
        frame[date_column], col_name=date_column, df_name=df_name
    )
    target_arr = _to_finite_float64_array(
        frame[target_column], f"Column {target_column!r} in {df_name}"
    )
    if (target_arr < 0.0).any():
        raise ValueError(
            f"Column {target_column!r} in {df_name} must be non-negative (>= 0)"
        )
    return pd.Series(target_arr, index=frame.index, dtype="float64", name=target_column)


def _validate_calendar_columns(
    df: pd.DataFrame,
    *,
    df_name: str,
    calendar_features: tuple[str, ...],
    categorical_domains: Mapping[str, tuple[int, ...]],
    ordered_columns: frozenset[str],
) -> None:
    missing_cal = [col for col in calendar_features if col not in df.columns]
    if missing_cal:
        raise ValueError(
            f"{df_name} is missing required calendar column(s): {missing_cal}"
        )
    for col in calendar_features:
        series = df[col]
        dtype = series.dtype
        if not isinstance(dtype, pd.CategoricalDtype):
            raise ValueError(
                f"Column {col!r} in {df_name} must have pd.CategoricalDtype, "
                f"got {dtype}; raw or numeric dtypes are not coerced"
            )
        if dtype.categories.dtype != np.dtype("int64"):
            raise ValueError(
                f"Column {col!r} in {df_name} must have int64 categories, "
                f"got {dtype.categories.dtype}"
            )
        expected_cats = list(categorical_domains[col])
        if list(dtype.categories) != expected_cats:
            raise ValueError(
                f"Column {col!r} in {df_name} has mismatched CategoricalDtype "
                f"categories {list(dtype.categories)}; expected {expected_cats}"
            )
        expected_ordered = col in ordered_columns
        if bool(dtype.ordered) != expected_ordered:
            raise ValueError(
                f"Column {col!r} in {df_name} has CategoricalDtype "
                f"ordered={bool(dtype.ordered)}; expected ordered={expected_ordered}"
            )
        if series.isna().any():
            raise ValueError(
                f"Column {col!r} in {df_name} must not contain null values"
            )


def _enforce_seam(
    history_df: pd.DataFrame,
    target_df: pd.DataFrame,
    *,
    date_column: str,
) -> None:
    history_max = pd.Timestamp(history_df[date_column].max())
    target_min = pd.Timestamp(target_df[date_column].min())
    if history_max + pd.Timedelta(days=1) != target_min:
        raise ValueError(
            "history_df and target_df must form a contiguous 1-day seam: "
            f"{history_max} + 1 day != {target_min}"
        )


def _build_lag_calendar_features_impl(
    target_df: pd.DataFrame,
    *,
    history_df: pd.DataFrame | None = None,
    calendar_features: tuple[str, ...] = ("weekday", "mnth", "holiday", "workingday"),
    lag_steps: tuple[int, ...] = (1, 7, 14),
    target_column: str = "cnt",
    date_column: str = "dteday",
    categorical_domains: Mapping[str, tuple[int, ...]] | None = None,
    ordered_columns: frozenset[str] | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    norm_calendar, norm_lags, norm_target, norm_date = _validate_feature_spec(
        calendar_features=calendar_features,
        lag_steps=lag_steps,
        target_column=target_column,
        date_column=date_column,
    )
    norm_domains, resolved_ordered = _normalize_categorical_domains(
        categorical_domains,
        norm_calendar,
        ordered_columns=ordered_columns,
    )

    max_lag = max(norm_lags)
    min_target_rows = 1 if history_df is not None else max_lag + 1
    target_cnt = _validate_dates_and_target(
        target_df,
        df_name="target_df",
        date_column=norm_date,
        target_column=norm_target,
        min_rows=min_target_rows,
    )
    _validate_calendar_columns(
        target_df,
        df_name="target_df",
        calendar_features=norm_calendar,
        categorical_domains=norm_domains,
        ordered_columns=resolved_ordered,
    )

    X = target_df[list(norm_calendar)].copy()

    if history_df is None:
        raw_target = pd.Series(
            target_cnt.to_numpy(dtype=np.float64),
            index=target_df.index,
            dtype="float64",
            name=norm_target,
        )
        for lag in norm_lags:
            X[f"lag_{lag}"] = (
                raw_target.shift(lag).astype("float64").to_numpy(dtype=np.float64)
            )
        X_out = X.iloc[max_lag:].copy()
        y_out = target_cnt.iloc[max_lag:].copy()
    else:
        history_cnt = _validate_dates_and_target(
            history_df,
            df_name="history_df",
            date_column=norm_date,
            target_column=norm_target,
            min_rows=max_lag,
        )
        _enforce_seam(history_df, target_df, date_column=norm_date)
        combined = pd.concat(
            [history_cnt.iloc[-max_lag:], target_cnt],
            ignore_index=True,
        )
        for lag in norm_lags:
            X[f"lag_{lag}"] = (
                combined.shift(lag)
                .iloc[max_lag:]
                .astype("float64")
                .to_numpy(dtype=np.float64)
            )
        X_out = X
        y_out = target_cnt.copy()

    if X_out.isna().any().any() or y_out.isna().any():
        raise ValueError("Lag feature construction produced unexpected null values")
    return X_out, y_out


def build_lag_calendar_features(
    target_df: pd.DataFrame,
    *,
    history_df: pd.DataFrame | None = None,
    calendar_features: tuple[str, ...] = ("weekday", "mnth", "holiday", "workingday"),
    lag_steps: tuple[int, ...] = (1, 7, 14),
    target_column: str = "cnt",
    date_column: str = "dteday",
    categorical_domains: Mapping[str, tuple[int, ...]] | None = None,
) -> tuple[pd.DataFrame, pd.Series]:
    """Build leakage-free calendar and causal lag features for demand forecasting."""
    return _build_lag_calendar_features_impl(
        target_df,
        history_df=history_df,
        calendar_features=calendar_features,
        lag_steps=lag_steps,
        target_column=target_column,
        date_column=date_column,
        categorical_domains=categorical_domains,
    )


@dataclass(frozen=True)
class LearnedForecaster:
    """Immutable fitted forecaster supporting recursive and one-step prediction."""

    name: str
    estimator: Pipeline | HistGradientBoostingRegressor
    calendar_features: tuple[str, ...]
    lag_steps: tuple[int, ...]
    categorical_domains: Mapping[str, tuple[int, ...]]
    target_column: str
    date_column: str
    history_tail: pd.DataFrame

    def __post_init__(self) -> None:
        norm_name = _validate_non_empty_str(self.name, "name")
        if not isinstance(self.estimator, (Pipeline, HistGradientBoostingRegressor)):
            raise TypeError(
                "estimator must be a Pipeline or HistGradientBoostingRegressor, "
                f"got {type(self.estimator).__name__}"
            )
        norm_calendar, norm_lags, norm_target, norm_date = _validate_feature_spec(
            calendar_features=self.calendar_features,
            lag_steps=self.lag_steps,
            target_column=self.target_column,
            date_column=self.date_column,
        )
        norm_domains, _ = _normalize_categorical_domains(
            self.categorical_domains,
            norm_calendar,
        )
        max_lag = max(norm_lags)
        _validate_dates_and_target(
            self.history_tail,
            df_name="history_tail",
            date_column=norm_date,
            target_column=norm_target,
            min_rows=max_lag,
        )

        object.__setattr__(self, "name", norm_name)
        object.__setattr__(self, "calendar_features", norm_calendar)
        object.__setattr__(self, "lag_steps", norm_lags)
        object.__setattr__(self, "categorical_domains", norm_domains)
        object.__setattr__(self, "target_column", norm_target)
        object.__setattr__(self, "date_column", norm_date)
        object.__setattr__(self, "history_tail", self.history_tail.copy())

    def _ordered_columns(self) -> frozenset[str]:
        return getattr(self, "_ordered_features", frozenset())

    def _resolve_history(self, history_df: pd.DataFrame | None) -> pd.DataFrame:
        max_lag = max(self.lag_steps)
        if history_df is None:
            return self.history_tail.iloc[-max_lag:].copy()
        _validate_dates_and_target(
            history_df,
            df_name="history_df",
            date_column=self.date_column,
            target_column=self.target_column,
            min_rows=max_lag,
        )
        return history_df[[self.date_column, self.target_column]].iloc[-max_lag:].copy()

    def predict_recursive(
        self,
        future_df: pd.DataFrame,
        history_df: pd.DataFrame | None = None,
    ) -> pd.Series:
        """Forecast ``future_df`` recursively using only calendar columns."""
        frame = _validate_dataframe_structure(future_df, "future_df")
        required_cols = [self.date_column, *self.calendar_features]
        missing = [col for col in required_cols if col not in frame.columns]
        if missing:
            raise ValueError(
                f"future_df is missing required column(s): {missing}"
            )

        # Immediately slice only date and calendar features so future targets
        # or weather columns can never be read during recursive rollouts.
        future_calendar = frame[required_cols].copy()
        _validate_contiguous_daily_dates(
            future_calendar[self.date_column],
            col_name=self.date_column,
            df_name="future_df",
        )
        _validate_calendar_columns(
            future_calendar,
            df_name="future_df",
            calendar_features=self.calendar_features,
            categorical_domains=self.categorical_domains,
            ordered_columns=self._ordered_columns(),
        )

        history = self._resolve_history(history_df)
        _enforce_seam(history, future_calendar, date_column=self.date_column)

        lag_columns = tuple(f"lag_{lag}" for lag in self.lag_steps)
        ordered_cols = [*self.calendar_features, *lag_columns]
        cnt_buffer = list(history[self.target_column].to_numpy(dtype=np.float64))

        preds: list[float] = []
        for i in range(len(future_calendar)):
            step_df = future_calendar.iloc[[i]][list(self.calendar_features)].copy()
            for lag, lag_col in zip(self.lag_steps, lag_columns, strict=True):
                step_df[lag_col] = np.float64(cnt_buffer[-lag])
            step_df = step_df[ordered_cols]
            y_hat = float(self.estimator.predict(step_df)[0])
            cnt_buffer.append(y_hat)
            preds.append(y_hat)

        return pd.Series(
            preds,
            index=future_calendar.index,
            dtype="float64",
            name=self.name,
        )

    def predict_one_step(
        self,
        target_df: pd.DataFrame,
        history_df: pd.DataFrame | None = None,
    ) -> pd.Series:
        """Predict one step ahead on ``target_df`` using strictly causal observed lags."""
        history = self._resolve_history(history_df)
        X_eval, _ = _build_lag_calendar_features_impl(
            target_df,
            history_df=history,
            calendar_features=self.calendar_features,
            lag_steps=self.lag_steps,
            target_column=self.target_column,
            date_column=self.date_column,
            categorical_domains=self.categorical_domains,
            ordered_columns=self._ordered_columns(),
        )
        preds = np.asarray(self.estimator.predict(X_eval), dtype=np.float64)
        return pd.Series(
            preds,
            index=target_df.index,
            dtype="float64",
            name=self.name,
        )


def _resolve_models_and_data_config(
    config: PipelineConfig | ModelsConfig | None,
) -> tuple[ModelsConfig, DataContractConfig]:
    if config is None:
        cfg = load_config()
        return cfg.models, cfg.data
    if isinstance(config, PipelineConfig):
        return config.models, config.data
    if isinstance(config, ModelsConfig):
        return config, _default_data_contract()
    raise ValueError(
        "config must be PipelineConfig, ModelsConfig, or None; "
        f"got {type(config).__name__}"
    )


def _prepare_training_inputs(
    train: pd.DataFrame,
    config: PipelineConfig | ModelsConfig | None,
) -> tuple[
    ModelsConfig,
    DataContractConfig,
    Mapping[str, tuple[int, ...]],
    frozenset[str],
    pd.DataFrame,
    pd.Series,
    pd.DataFrame,
]:
    models_cfg, data_cfg = _resolve_models_and_data_config(config)
    all_domains = {
        **data_cfg.categorical_domains,
        **data_cfg.ordered_categorical_domains,
    }
    unknown = sorted(set(models_cfg.calendar_features) - set(all_domains))
    if unknown:
        raise ValueError(
            "models.calendar_features must belong to data.categorical_domains "
            f"or data.ordered_categorical_domains; unknown column(s): {unknown}"
        )

    calendar_domains = MappingProxyType(
        {col: all_domains[col] for col in models_cfg.calendar_features}
    )
    ordered_cols = frozenset(data_cfg.ordered_categorical_domains.keys()) & frozenset(
        models_cfg.calendar_features
    )

    X_train, y_train = _build_lag_calendar_features_impl(
        train,
        history_df=None,
        calendar_features=models_cfg.calendar_features,
        lag_steps=models_cfg.lag_steps,
        target_column=data_cfg.target_column,
        date_column=data_cfg.date_column,
        categorical_domains=calendar_domains,
        ordered_columns=ordered_cols,
    )
    max_lag = max(models_cfg.lag_steps)
    history_tail = (
        train[[data_cfg.date_column, data_cfg.target_column]].iloc[-max_lag:].copy()
    )
    return (
        models_cfg,
        data_cfg,
        calendar_domains,
        ordered_cols,
        X_train,
        y_train,
        history_tail,
    )


def _build_forecaster(
    *,
    name: str,
    estimator: Pipeline | HistGradientBoostingRegressor,
    models_cfg: ModelsConfig,
    data_cfg: DataContractConfig,
    calendar_domains: Mapping[str, tuple[int, ...]],
    ordered_cols: frozenset[str],
    history_tail: pd.DataFrame,
) -> LearnedForecaster:
    forecaster = LearnedForecaster(
        name=name,
        estimator=estimator,
        calendar_features=models_cfg.calendar_features,
        lag_steps=models_cfg.lag_steps,
        categorical_domains=calendar_domains,
        target_column=data_cfg.target_column,
        date_column=data_cfg.date_column,
        history_tail=history_tail,
    )
    object.__setattr__(forecaster, "_ordered_features", ordered_cols)
    return forecaster


def fit_ridge(
    train: pd.DataFrame,
    config: PipelineConfig | ModelsConfig | None = None,
) -> LearnedForecaster:
    """Fit a leakage-free Ridge regression forecaster on post-warmup ``train`` rows."""
    (
        models_cfg,
        data_cfg,
        calendar_domains,
        ordered_cols,
        X_train,
        y_train,
        history_tail,
    ) = _prepare_training_inputs(train, config)

    lag_columns = [f"lag_{lag}" for lag in models_cfg.lag_steps]
    calendar_list = list(models_cfg.calendar_features)
    categories = [list(calendar_domains[col]) for col in models_cfg.calendar_features]

    preprocessor = ColumnTransformer(
        transformers=[
            ("lags", StandardScaler(), lag_columns),
            (
                "calendar",
                OneHotEncoder(
                    categories=categories,
                    handle_unknown="ignore",
                    sparse_output=False,
                    dtype=np.float64,
                ),
                calendar_list,
            ),
        ],
    )
    estimator = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            (
                "regressor",
                Ridge(
                    alpha=models_cfg.ridge.alpha,
                    random_state=models_cfg.random_state,
                ),
            ),
        ]
    )
    estimator.fit(X_train, y_train)

    return _build_forecaster(
        name="ridge",
        estimator=estimator,
        models_cfg=models_cfg,
        data_cfg=data_cfg,
        calendar_domains=calendar_domains,
        ordered_cols=ordered_cols,
        history_tail=history_tail,
    )


def fit_hist_gradient_boosting(
    train: pd.DataFrame,
    config: PipelineConfig | ModelsConfig | None = None,
) -> LearnedForecaster:
    """Fit a leakage-free HistGradientBoostingRegressor forecaster on ``train``."""
    (
        models_cfg,
        data_cfg,
        calendar_domains,
        ordered_cols,
        X_train,
        y_train,
        history_tail,
    ) = _prepare_training_inputs(train, config)

    hgb_cfg = models_cfg.hist_gradient_boosting
    estimator = HistGradientBoostingRegressor(
        max_iter=hgb_cfg.max_iter,
        learning_rate=hgb_cfg.learning_rate,
        max_depth=hgb_cfg.max_depth,
        min_samples_leaf=hgb_cfg.min_samples_leaf,
        l2_regularization=hgb_cfg.l2_regularization,
        categorical_features=list(models_cfg.calendar_features),
        early_stopping=False,
        random_state=models_cfg.random_state,
    )
    estimator.fit(X_train, y_train)

    return _build_forecaster(
        name="hist_gradient_boosting",
        estimator=estimator,
        models_cfg=models_cfg,
        data_cfg=data_cfg,
        calendar_domains=calendar_domains,
        ordered_cols=ordered_cols,
        history_tail=history_tail,
    )
