"""Pydantic response schemas and query parameter types for the MetroCycle API."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict

HorizonParam = Literal[7, 14, 30]
ModelName = Literal["seasonal_naive", "moving_average_7", "ridge", "hgbr"]
ScenarioName = Literal["lower", "base", "higher"]


class HealthResponse(BaseModel):
    """Health check response payload."""

    model_config = ConfigDict(frozen=True)

    status: Literal["ok"] = "ok"


class TimeSeriesPoint(BaseModel):
    """Single dated demand observation or forecast value."""

    model_config = ConfigDict(frozen=True)

    date: str
    value: float


class MetricsSummary(BaseModel):
    """Holdout evaluation metrics for a single forecasting model."""

    model_config = ConfigDict(frozen=True)

    mae: float
    rmse: float
    wape: float


class ForecastResponse(BaseModel):
    """Historical demand window, forward forecast points, and model test metrics."""

    model_config = ConfigDict(frozen=True)

    model: ModelName
    selected_model: ModelName
    horizon: HorizonParam
    scenario: ScenarioName = "base"
    historical: list[TimeSeriesPoint]
    forecast: list[TimeSeriesPoint]
    metrics: MetricsSummary


class CapacityRow(BaseModel):
    """Single day in the capacity staffing/unit plan."""

    model_config = ConfigDict(frozen=True)

    date: str
    forecast_demand: float
    units_required: int


class CapacitySummary(BaseModel):
    """Aggregate demand and unit statistics over the requested horizon."""

    model_config = ConfigDict(frozen=True)

    scenario: ScenarioName
    demand_multiplier: float
    rentals_per_unit: float
    total_demand: float
    mean_demand: float
    peak_demand: float
    total_units: int
    mean_units: float
    peak_units: int


class CapacityResponse(BaseModel):
    """Scenario capacity plan rows and horizon summary statistics."""

    model_config = ConfigDict(frozen=True)

    model: ModelName
    selected_model: ModelName
    horizon: HorizonParam
    scenario: ScenarioName
    rows: list[CapacityRow]
    summary: CapacitySummary


class UploadResponse(BaseModel):
    """Response payload returned after successful CSV validation and retraining."""

    model_config = ConfigDict(frozen=True)

    status: Literal["ok"] = "ok"
    message: str
    filename: str
    rows_loaded: int
    date_start: str
    date_end: str
    selected_model: ModelName


class UploadErrorResponse(BaseModel):
    """Structured HTTP 400 error payload for rejected CSV dataset uploads."""

    model_config = ConfigDict(frozen=True)

    detail: str
    errors: list[str]


class ResetResponse(BaseModel):
    """Response payload returned after resetting to the default sample dataset."""

    model_config = ConfigDict(frozen=True)

    status: Literal["ok"] = "ok"
    message: str
    selected_model: ModelName
