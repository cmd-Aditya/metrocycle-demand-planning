"""Integration and contract tests for the MetroCycle FastAPI backend."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import FrozenInstanceError
from pathlib import Path

from fastapi.testclient import TestClient
import pandas as pd
import pytest

from backend.main import app, create_app
from backend.service import (
    HISTORICAL_WINDOW_DAYS,
    MetroCycleService,
    get_cached_service,
    reset_active_service,
)
from metrocycle.config import load_config
from metrocycle.pipeline import MODEL_KEYS, run_pipeline


@pytest.fixture(autouse=True)
def _reset_service_after_test() -> Iterator[None]:
    yield
    reset_active_service()
    app.state.service = None


@pytest.fixture
def client() -> Iterator[TestClient]:
    with TestClient(app) as test_client:
        yield test_client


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
    assert payload["scenario"] == "base"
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
@pytest.mark.parametrize("model", list(MODEL_KEYS))
def test_forecast_endpoint_scenarios_apply_multipliers_and_match_capacity(
    horizon: int,
    model: str,
) -> None:
    expected_multipliers = {"lower": 0.90, "base": 1.00, "higher": 1.10}
    series_by_scenario: dict[str, list[tuple[str, float]]] = {}

    with TestClient(app) as client:
        for scenario in ("lower", "base", "higher"):
            forecast_resp = client.get(
                "/api/forecast",
                params={"horizon": horizon, "model": model, "scenario": scenario},
            )
            assert forecast_resp.status_code == 200
            forecast_payload = forecast_resp.json()
            assert forecast_payload["model"] == model
            assert forecast_payload["horizon"] == horizon
            assert forecast_payload["scenario"] == scenario
            assert len(forecast_payload["forecast"]) == horizon

            capacity_resp = client.get(
                "/api/capacity",
                params={"horizon": horizon, "model": model, "scenario": scenario},
            )
            assert capacity_resp.status_code == 200
            capacity_payload = capacity_resp.json()
            assert capacity_payload["summary"]["demand_multiplier"] == pytest.approx(
                expected_multipliers[scenario]
            )

            points: list[tuple[str, float]] = []
            for point, row in zip(
                forecast_payload["forecast"],
                capacity_payload["rows"],
                strict=True,
            ):
                assert point["date"] == row["date"]
                assert point["value"] == pytest.approx(row["forecast_demand"])
                points.append((point["date"], float(point["value"])))
            series_by_scenario[scenario] = points

    for (l_date, l_val), (b_date, b_val), (h_date, h_val) in zip(
        series_by_scenario["lower"],
        series_by_scenario["base"],
        series_by_scenario["higher"],
        strict=True,
    ):
        assert l_date == b_date == h_date
        assert l_val == pytest.approx(b_val * 0.90)
        assert h_val == pytest.approx(b_val * 1.10)
        assert l_val < b_val < h_val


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
        ("/api/forecast", {"scenario": "extreme"}),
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

    with pytest.raises(ValueError, match=r"scenario must be one of"):
        service_a.get_forecast(scenario="extreme")  # type: ignore[arg-type]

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


def _build_invalid_upload_cases() -> list[tuple[str, str, bytes, str]]:
    cfg = load_config()
    raw_df = pd.read_csv(
        cfg.project_root / cfg.paths.raw_day_csv,
        dtype={cfg.data.date_column: "string"},
    )
    sample_30 = raw_df.head(30).copy()
    valid_30_bytes = sample_30.to_csv(index=False, lineterminator="\n").encode("utf-8")

    missing_cnt = sample_30.drop(columns=["cnt"])
    missing_cnt_bytes = missing_cnt.to_csv(index=False, lineterminator="\n").encode(
        "utf-8"
    )

    bad_date = sample_30.copy()
    bad_date["dteday"] = pd.to_datetime(
        bad_date["dteday"], format="%d-%m-%Y"
    ).dt.strftime("%Y-%m-%d")
    bad_date_bytes = bad_date.to_csv(index=False, lineterminator="\n").encode("utf-8")

    bad_sum = sample_30.copy()
    bad_sum.loc[bad_sum.index[0], "cnt"] = int(bad_sum.loc[bad_sum.index[0], "cnt"]) + 1
    bad_sum_bytes = bad_sum.to_csv(index=False, lineterminator="\n").encode("utf-8")

    bad_season = sample_30.copy()
    bad_season.loc[bad_season.index[0], "season"] = 9
    bad_season_bytes = bad_season.to_csv(index=False, lineterminator="\n").encode(
        "utf-8"
    )

    short_15 = raw_df.head(15).copy()
    short_15_bytes = short_15.to_csv(index=False, lineterminator="\n").encode("utf-8")

    return [
        ("missing_cnt", "missing_cnt.csv", missing_cnt_bytes, "cnt"),
        ("wrong_date_format", "bad_date.csv", bad_date_bytes, "%d-%m-%Y"),
        (
            "cnt_mismatch",
            "bad_sum.csv",
            bad_sum_bytes,
            "cnt must equal casual + registered",
        ),
        ("out_of_domain_season", "bad_season.csv", bad_season_bytes, "season"),
        ("empty_file", "empty.csv", b"", "empty"),
        ("non_csv_extension", "data.txt", valid_30_bytes, ".csv"),
        ("path_traversal", "../../evil.csv", missing_cnt_bytes, "cnt"),
        ("too_few_rows", "short.csv", short_15_bytes, "21"),
    ]


def test_upload_valid_csv_retrains_and_updates_forecast_and_capacity(
    client: TestClient,
) -> None:
    cfg = load_config()
    raw_csv_path = cfg.project_root / cfg.paths.raw_day_csv
    raw_bytes_before = raw_csv_path.read_bytes()

    baseline_forecast = client.get(
        "/api/forecast",
        params={"horizon": 14, "model": "moving_average_7"},
    )
    baseline_capacity = client.get(
        "/api/capacity",
        params={"horizon": 14, "scenario": "base", "model": "moving_average_7"},
    )
    assert baseline_forecast.status_code == 200
    assert baseline_capacity.status_code == 200
    base_fc_payload = baseline_forecast.json()
    base_cap_payload = baseline_capacity.json()

    raw_df = pd.read_csv(
        raw_csv_path,
        dtype={cfg.data.date_column: "string"},
    )
    custom_df = raw_df.tail(60).copy()
    custom_df["casual"] = custom_df["casual"].astype(int) * 2
    custom_df["registered"] = custom_df["registered"].astype(int) * 2
    custom_df["cnt"] = custom_df["casual"] + custom_df["registered"]
    expected_last_cnt = float(custom_df["cnt"].iloc[-1])

    csv_bytes = custom_df.to_csv(index=False, lineterminator="\n").encode("utf-8")
    upload_resp = client.post(
        "/api/upload",
        files={"file": ("client_doubled.csv", csv_bytes, "text/csv")},
    )
    assert upload_resp.status_code == 200
    upload_payload = upload_resp.json()
    assert upload_payload["status"] == "ok"
    assert upload_payload["filename"] == "client_doubled.csv"
    assert upload_payload["rows_loaded"] == 60
    assert upload_payload["date_start"] == "2012-11-02"
    assert upload_payload["date_end"] == "2012-12-31"
    assert upload_payload["selected_model"] in MODEL_KEYS
    assert isinstance(upload_payload["message"], str) and upload_payload["message"]

    assert raw_csv_path.read_bytes() == raw_bytes_before
    interim_dir = cfg.project_root / "data" / "interim"
    assert list(interim_dir.glob("temp_upload_*.csv")) == []

    updated_forecast = client.get(
        "/api/forecast",
        params={"horizon": 14, "model": "moving_average_7"},
    )
    updated_capacity = client.get(
        "/api/capacity",
        params={"horizon": 14, "scenario": "base", "model": "moving_average_7"},
    )
    assert updated_forecast.status_code == 200
    assert updated_capacity.status_code == 200
    new_fc_payload = updated_forecast.json()
    new_cap_payload = updated_capacity.json()

    assert new_fc_payload["selected_model"] == upload_payload["selected_model"]
    assert new_cap_payload["selected_model"] == upload_payload["selected_model"]
    assert len(new_fc_payload["historical"]) == 60
    assert new_fc_payload["historical"][-1]["value"] == pytest.approx(expected_last_cnt)
    assert new_fc_payload["forecast"][0]["value"] == pytest.approx(
        base_fc_payload["forecast"][0]["value"] * 2.0
    )
    assert new_cap_payload["summary"]["total_demand"] == pytest.approx(
        base_cap_payload["summary"]["total_demand"] * 2.0
    )
    assert new_cap_payload["summary"]["total_units"] > base_cap_payload["summary"]["total_units"]


@pytest.mark.parametrize(
    ("case", "filename", "payload", "expected_substr"),
    _build_invalid_upload_cases(),
)
def test_upload_rejects_invalid_csv_with_400_and_preserves_existing_service(
    client: TestClient,
    case: str,
    filename: str,
    payload: bytes,
    expected_substr: str,
) -> None:
    baseline_resp = client.get("/api/forecast", params={"horizon": 14})
    assert baseline_resp.status_code == 200
    baseline_payload = baseline_resp.json()

    upload_resp = client.post(
        "/api/upload",
        files={"file": (filename, payload, "text/csv")},
    )
    assert upload_resp.status_code == 400, f"case={case} unexpectedly returned {upload_resp.status_code}"
    error_body = upload_resp.json()
    assert isinstance(error_body.get("detail"), str) and error_body["detail"]
    assert isinstance(error_body.get("errors"), list) and len(error_body["errors"]) >= 1
    assert expected_substr.lower() in error_body["detail"].lower()
    assert any(expected_substr.lower() in err.lower() for err in error_body["errors"])
    assert "temp_upload_" not in error_body["detail"]
    assert all("temp_upload_" not in err for err in error_body["errors"])

    cfg = load_config()
    interim_dir = cfg.project_root / "data" / "interim"
    assert list(interim_dir.glob("temp_upload_*.csv")) == []
    assert not (cfg.project_root / "evil.csv").exists()

    after_resp = client.get("/api/forecast", params={"horizon": 14})
    assert after_resp.status_code == 200
    assert after_resp.json() == baseline_payload


def test_upload_cors_preflight_allows_post(client: TestClient) -> None:
    response = client.options(
        "/api/upload",
        headers={
            "Origin": "http://localhost:3000",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert response.status_code == 200
    assert response.headers.get("access-control-allow-origin") == "http://localhost:3000"
    allow_methods = response.headers.get("access-control-allow-methods", "")
    assert "POST" in [method.strip().upper() for method in allow_methods.split(",")]


def test_reset_endpoint_reverts_to_default_sample_dataset(
    client: TestClient,
) -> None:
    cfg = load_config()
    raw_csv_path = cfg.project_root / cfg.paths.raw_day_csv

    baseline_forecast_resp = client.get(
        "/api/forecast",
        params={"horizon": 14},
    )
    assert baseline_forecast_resp.status_code == 200
    baseline_forecast = baseline_forecast_resp.json()

    raw_df = pd.read_csv(
        raw_csv_path,
        dtype={cfg.data.date_column: "string"},
    )
    custom_df = raw_df.tail(60).copy()
    custom_df["casual"] = custom_df["casual"].astype(int) * 2
    custom_df["registered"] = custom_df["registered"].astype(int) * 2
    custom_df["cnt"] = custom_df["casual"] + custom_df["registered"]
    csv_bytes = custom_df.to_csv(index=False, lineterminator="\n").encode("utf-8")

    upload_resp = client.post(
        "/api/upload",
        files={"file": ("client_doubled.csv", csv_bytes, "text/csv")},
    )
    assert upload_resp.status_code == 200

    uploaded_forecast_resp = client.get(
        "/api/forecast",
        params={"horizon": 14},
    )
    assert uploaded_forecast_resp.status_code == 200
    uploaded_forecast = uploaded_forecast_resp.json()
    assert uploaded_forecast != baseline_forecast
    assert uploaded_forecast["forecast"] != baseline_forecast["forecast"]
    assert uploaded_forecast["historical"][-1]["value"] == pytest.approx(
        baseline_forecast["historical"][-1]["value"] * 2.0
    )

    reset_resp = client.post("/api/reset")
    assert reset_resp.status_code == 200
    reset_payload = reset_resp.json()
    assert reset_payload["status"] == "ok"
    assert isinstance(reset_payload["message"], str) and reset_payload["message"]
    assert reset_payload["selected_model"] in MODEL_KEYS
    assert reset_payload["selected_model"] == baseline_forecast["selected_model"]

    reverted_forecast_resp = client.get(
        "/api/forecast",
        params={"horizon": 14},
    )
    assert reverted_forecast_resp.status_code == 200
    assert reverted_forecast_resp.json() == baseline_forecast
