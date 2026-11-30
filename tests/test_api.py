"""Integration and contract tests for the MetroCycle FastAPI backend."""

from __future__ import annotations

from dataclasses import FrozenInstanceError
from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from backend.main import app, create_app
from backend.service import (
    HISTORICAL_WINDOW_DAYS,
    MetroCycleService,
    get_cached_service,
)
from metrocycle.pipeline import MODEL_KEYS, run_pipeline


def test_health_endpoint() -> None:
    with TestClient(app) as client:
        response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


@pytest.mark.parametrize("horizon", [7, 14, 30])
@pytest.mark.parametrize("model", list(MODEL_KEYS))
def test_forecast_endpoint_valid_combinations(horizon: int, model: str) -> None:
    with TestClient(app) as client:
        response = client.get(
            "/api/forecast",
            params={"horizon": horizon, "model": model},
        )
    assert response.status_code == 200
    payload = response.json()

    assert payload["model"] == model
    assert payload["selected_model"] in MODEL_KEYS
    assert payload["horizon"] == horizon
    assert len(payload["historical"]) == HISTORICAL_WINDOW_DAYS
    assert payload["historical"][0]["date"] == "2012-11-02"
    assert payload["historical"][-1]["date"] == "2012-12-31"

    assert len(payload["forecast"]) == horizon
    assert payload["forecast"][0]["date"] == "2013-01-01"
    assert set(payload["metrics"].keys()) == {"mae", "rmse", "wape"}
    for metric_val in payload["metrics"].values():
        assert isinstance(metric_val, float)
        assert metric_val >= 0.0


@pytest.mark.parametrize("horizon", [7, 14, 30])
@pytest.mark.parametrize("scenario", ["lower", "base", "higher"])
def test_capacity_endpoint_valid_combinations(
    horizon: int,
    scenario: str,
) -> None:
    with TestClient(app) as client:
        response = client.get(
            "/api/capacity",
            params={"horizon": horizon, "scenario": scenario},
        )
    assert response.status_code == 200
    payload = response.json()

    assert payload["model"] in MODEL_KEYS
    assert payload["selected_model"] == payload["model"]
    assert payload["horizon"] == horizon
    assert payload["scenario"] == scenario

    rows = payload["rows"]
    assert len(rows) == horizon
    assert rows[0]["date"] == "2013-01-01"
    for row in rows:
        assert set(row.keys()) == {"date", "forecast_demand", "units_required"}
        assert row["forecast_demand"] >= 0.0
        assert isinstance(row["units_required"], int)
        assert row["units_required"] >= 0

    summary = payload["summary"]
    assert summary["scenario"] == scenario
    total_demand = sum(r["forecast_demand"] for r in rows)
    total_units = sum(r["units_required"] for r in rows)
    assert summary["total_demand"] == pytest.approx(total_demand)
    assert summary["mean_demand"] == pytest.approx(total_demand / horizon)
    assert summary["peak_demand"] == pytest.approx(
        max(r["forecast_demand"] for r in rows)
    )
    assert summary["total_units"] == total_units
    assert summary["mean_units"] == pytest.approx(total_units / horizon)
    assert summary["peak_units"] == max(r["units_required"] for r in rows)


@pytest.mark.parametrize(
    ("path", "params"),
    [
        ("/api/forecast", {"horizon": "10"}),
        ("/api/forecast", {"horizon": "0"}),
        ("/api/forecast", {"horizon": "abc"}),
        ("/api/forecast", {"horizon": "true"}),
        ("/api/forecast", {"model": "xgboost"}),
        ("/api/capacity", {"horizon": "5"}),
        ("/api/capacity", {"scenario": "extreme"}),
        ("/api/capacity", {"model": "unknown"}),
    ],
)
def test_endpoints_reject_invalid_query_params_with_422(
    path: str,
    params: dict[str, str],
) -> None:
    with TestClient(app) as client:
        response = client.get(path, params=params)
    assert response.status_code == 422


def test_api_cors_headers_for_allowed_and_disallowed_origins(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    with TestClient(app) as client:
        allowed_get = client.get(
            "/api/health",
            headers={"Origin": "http://localhost:3000"},
        )
        assert allowed_get.status_code == 200
        assert (
            allowed_get.headers.get("access-control-allow-origin")
            == "http://localhost:3000"
        )

        allowed_preflight = client.options(
            "/api/forecast",
            headers={
                "Origin": "http://127.0.0.1:3000",
                "Access-Control-Request-Method": "GET",
            },
        )
        assert allowed_preflight.status_code == 200
        assert (
            allowed_preflight.headers.get("access-control-allow-origin")
            == "http://127.0.0.1:3000"
        )
        assert allowed_preflight.headers.get("access-control-allow-credentials") != "true"

        disallowed_get = client.get(
            "/api/health",
            headers={"Origin": "https://evil.example.com"},
        )
        assert disallowed_get.status_code == 200
        assert "access-control-allow-origin" not in disallowed_get.headers

    monkeypatch.setenv("CORS_ORIGINS", "https://metrocycle.example.com")
    monkeypatch.setenv("CORS_ORIGIN_REGEX", r"https://.*\.vercel\.app")
    custom_app = create_app()
    with TestClient(custom_app) as custom_client:
        exact_ok = custom_client.get(
            "/api/health",
            headers={"Origin": "https://metrocycle.example.com"},
        )
        assert (
            exact_ok.headers.get("access-control-allow-origin")
            == "https://metrocycle.example.com"
        )

        regex_ok = custom_client.get(
            "/api/health",
            headers={"Origin": "https://metrocycle-preview.vercel.app"},
        )
        assert (
            regex_ok.headers.get("access-control-allow-origin")
            == "https://metrocycle-preview.vercel.app"
        )

        local_blocked = custom_client.get(
            "/api/health",
            headers={"Origin": "http://localhost:3000"},
        )
        assert "access-control-allow-origin" not in local_blocked.headers


def test_api_responses_are_deterministic_and_match_pipeline_metrics(
    tmp_path: Path,
) -> None:
    service_a = get_cached_service()
    service_b = get_cached_service()
    assert service_a is service_b
    assert isinstance(service_a, MetroCycleService)

    with pytest.raises(FrozenInstanceError, match=r"cannot assign to field"):
        service_a.selected_model = "ridge"  # type: ignore[misc]

    with pytest.raises(ValueError, match=r"horizon must be one of"):
        service_a.get_forecast(horizon=10)  # type: ignore[arg-type]

    artifacts = run_pipeline(horizon=14, output_dir=tmp_path)

    # Also test fallback when TestClient is invoked without entering lifespan.
    no_lifespan_client = TestClient(create_app())
    for model_key in MODEL_KEYS:
        resp_1 = no_lifespan_client.get(
            "/api/forecast",
            params={"horizon": 14, "model": model_key},
        )
        resp_2 = no_lifespan_client.get(
            "/api/forecast",
            params={"horizon": 14, "model": model_key},
        )
        assert resp_1.status_code == 200
        assert resp_1.json() == resp_2.json()
        assert resp_1.json()["selected_model"] == artifacts.selected_model
        assert resp_1.json()["metrics"] == pytest.approx(
            artifacts.metrics[model_key]["test"]
        )

    cap_resp = no_lifespan_client.get(
        "/api/capacity",
        params={"horizon": 14, "scenario": "base"},
    )
    assert cap_resp.status_code == 200
    cap_payload = cap_resp.json()
    assert cap_payload["selected_model"] == artifacts.selected_model
    for idx, row in enumerate(cap_payload["rows"]):
        assert row["date"] == artifacts.forecast_plan["date"].iloc[idx]
        assert row["forecast_demand"] == pytest.approx(
            float(artifacts.forecast_plan["base_demand"].iloc[idx])
        )
        assert row["units_required"] == int(
            artifacts.forecast_plan["base_units"].iloc[idx]
        )
