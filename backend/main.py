"""FastAPI application entrypoint for the MetroCycle forecasting API."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import os
from typing import Annotated, Any

from fastapi import FastAPI, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BeforeValidator

from backend.schemas import (
    CapacityResponse,
    ForecastResponse,
    HealthResponse,
    HorizonParam,
    ModelName,
    ScenarioName,
)
from backend.service import MetroCycleService, get_cached_service

_DEFAULT_CORS_ORIGINS = "http://localhost:3000,http://127.0.0.1:3000"


def _parse_horizon_query(value: object) -> object:
    """Coerce ASCII digit query strings (e.g. '7') before Literal[7, 14, 30] check."""
    if isinstance(value, str) and value.isascii() and value.isdigit():
        return int(value)
    return value


HorizonQuery = Annotated[
    HorizonParam,
    BeforeValidator(_parse_horizon_query),
    Query(),
]


def resolve_cors_settings() -> dict[str, Any]:
    """Build CORS middleware configuration from environment variables."""
    raw_origins = os.getenv("CORS_ORIGINS")
    if raw_origins is None:
        raw_origins = _DEFAULT_CORS_ORIGINS
    allow_origins = [
        origin.strip() for origin in raw_origins.split(",") if origin.strip()
    ]

    raw_regex = os.getenv("CORS_ORIGIN_REGEX")
    allow_origin_regex = (
        raw_regex.strip() if raw_regex is not None and raw_regex.strip() else None
    )

    return {
        "allow_origins": allow_origins,
        "allow_origin_regex": allow_origin_regex,
        "allow_credentials": False,
        "allow_methods": ["GET", "OPTIONS"],
        "allow_headers": ["*"],
    }


@asynccontextmanager
async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
    """Pre-warm the cached MetroCycleService during application startup."""
    fastapi_app.state.service = get_cached_service()
    yield


def _get_service(request: Request) -> MetroCycleService:
    service = getattr(request.app.state, "service", None)
    if service is None:
        service = get_cached_service()
        request.app.state.service = service
    return service


def create_app() -> FastAPI:
    """Construct and configure the FastAPI application."""
    fastapi_app = FastAPI(
        title="MetroCycle Demand Forecasting API",
        version="0.1.0",
        lifespan=lifespan,
    )
    fastapi_app.add_middleware(CORSMiddleware, **resolve_cors_settings())

    @fastapi_app.get("/api/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return HealthResponse(status="ok")

    @fastapi_app.get("/api/forecast", response_model=ForecastResponse)
    def forecast(
        request: Request,
        horizon: HorizonQuery = 14,
        model: Annotated[ModelName | None, Query()] = None,
    ) -> ForecastResponse:
        return _get_service(request).get_forecast(horizon=horizon, model=model)

    @fastapi_app.get("/api/capacity", response_model=CapacityResponse)
    def capacity(
        request: Request,
        horizon: HorizonQuery = 14,
        scenario: Annotated[ScenarioName, Query()] = "base",
        model: Annotated[ModelName | None, Query()] = None,
    ) -> CapacityResponse:
        return _get_service(request).get_capacity(
            horizon=horizon,
            scenario=scenario,
            model=model,
        )

    return fastapi_app


app = create_app()
