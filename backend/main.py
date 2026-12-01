"""FastAPI application entrypoint for the MetroCycle forecasting API."""

from __future__ import annotations

from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
import os
from pathlib import Path
import tempfile
from typing import Annotated, Any

from fastapi import FastAPI, File, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BeforeValidator

from backend.schemas import (
    CapacityResponse,
    ForecastResponse,
    HealthResponse,
    HorizonParam,
    ModelName,
    ResetResponse,
    ScenarioName,
    UploadErrorResponse,
    UploadResponse,
)
from backend.service import (
    MAX_UPLOAD_BYTES,
    DatasetValidationError,
    MetroCycleService,
    get_active_service,
    reset_active_service,
    retrain_from_csv,
)
from metrocycle.config import load_config

_DEFAULT_CORS_ORIGINS = "http://localhost:3000,http://127.0.0.1:3000"
_UPLOAD_CHUNK_BYTES = 64 * 1024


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
        "allow_methods": ["GET", "POST", "OPTIONS"],
        "allow_headers": ["*"],
    }


@asynccontextmanager
async def lifespan(fastapi_app: FastAPI) -> AsyncIterator[None]:
    """Pre-warm the active MetroCycleService during application startup."""
    fastapi_app.state.service = get_active_service()
    yield


def _get_service(request: Request) -> MetroCycleService:
    service = get_active_service()
    request.app.state.service = service
    return service


def _upload_error_response(
    detail: str,
    errors: Sequence[str] | None = None,
) -> JSONResponse:
    error_list = [detail] if not errors else list(errors)
    payload = UploadErrorResponse(detail=detail, errors=error_list)
    return JSONResponse(status_code=400, content=payload.model_dump())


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
        scenario: Annotated[ScenarioName, Query()] = "base",
        model: Annotated[ModelName | None, Query()] = None,
    ) -> ForecastResponse:
        return _get_service(request).get_forecast(
            horizon=horizon,
            model=model,
            scenario=scenario,
        )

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

    @fastapi_app.post(
        "/api/upload",
        response_model=UploadResponse,
        responses={400: {"model": UploadErrorResponse}},
    )
    def upload(
        request: Request,
        file: Annotated[UploadFile, File(...)],
    ) -> UploadResponse | JSONResponse:
        raw_filename = (file.filename or "").strip()
        if not raw_filename.lower().endswith(".csv"):
            return _upload_error_response(
                "Uploaded file must have a .csv extension."
            )

        sanitized_input = (file.filename or "upload.csv").replace("\\", "/")
        display_name = Path(sanitized_input).name.strip() or "upload.csv"

        total_bytes = 0
        chunks: list[bytes] = []
        try:
            while True:
                chunk = file.file.read(_UPLOAD_CHUNK_BYTES)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > MAX_UPLOAD_BYTES:
                    max_mib = MAX_UPLOAD_BYTES // (1024 * 1024)
                    return _upload_error_response(
                        f"Uploaded CSV exceeds maximum size limit of {max_mib} MiB."
                    )
                chunks.append(chunk)
        finally:
            file.file.close()

        if total_bytes == 0:
            return _upload_error_response("Uploaded CSV file is empty.")

        payload_bytes = b"".join(chunks)
        cfg = load_config()
        temp_dir = cfg.project_root / "data" / "interim"
        temp_dir.mkdir(parents=True, exist_ok=True)
        temp_path: Path | None = None

        try:
            with tempfile.NamedTemporaryFile(
                mode="wb",
                dir=temp_dir,
                prefix="temp_upload_",
                suffix=".csv",
                delete=False,
            ) as tmp_file:
                temp_path = Path(tmp_file.name)
                tmp_file.write(payload_bytes)

            new_service, rows_loaded, date_start, date_end = retrain_from_csv(
                temp_path, config=cfg
            )
        except DatasetValidationError as exc:
            return _upload_error_response(str(exc), list(exc.errors))
        finally:
            if temp_path is not None:
                temp_path.unlink(missing_ok=True)

        request.app.state.service = new_service
        return UploadResponse(
            status="ok",
            message=(
                f"Loaded {rows_loaded} days ({date_start} to {date_end}) and "
                f"retrained models (selected {new_service.selected_model})."
            ),
            filename=display_name,
            rows_loaded=rows_loaded,
            date_start=date_start,
            date_end=date_end,
            selected_model=new_service.selected_model,
        )

    @fastapi_app.post("/api/reset", response_model=ResetResponse)
    def reset(request: Request) -> ResetResponse:
        reset_active_service()
        service = get_active_service()
        request.app.state.service = service
        return ResetResponse(
            status="ok",
            message="Reverted to the default MetroCycle sample dataset.",
            selected_model=service.selected_model,
        )

    return fastapi_app


app = create_app()
