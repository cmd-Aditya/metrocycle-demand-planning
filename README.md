<div align="center">

<img src="assets/logo.png" alt="MetroCycle Logo" width="84" height="84" />

# MetroCycle

### Demand Forecasting & Capacity Planning for Bike-Share Operations

*Know where the bikes will be needed, before the riders do.*

![Version](https://img.shields.io/badge/version-v2.0.0-E65C00?style=for-the-badge)
![Status](https://img.shields.io/badge/status-stable%20checkpoint-16A34A?style=for-the-badge)
![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115%2B-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![Next.js](https://img.shields.io/badge/Next.js-14-111827?style=for-the-badge&logo=nextdotjs&logoColor=white)
![Lint](https://img.shields.io/badge/lint-ruff-D7FF64?style=for-the-badge&logo=ruff&logoColor=black)
![Tests](https://img.shields.io/badge/tests-155%20pytest-0A9EDC?style=for-the-badge&logo=pytest&logoColor=white)
![CI](https://img.shields.io/badge/CI-GitHub%20Actions-2088FF?style=for-the-badge&logo=githubactions&logoColor=white)

[Overview](#-overview) •
[Screenshots](#-dashboard-preview) •
[Features](#-features) •
[Architecture](#-architecture) •
[Model Performance](#-model-performance) •
[API Reference](#-api-reference) •
[Quick Start](#-quick-start) •
[Roadmap](#-roadmap) •
[Version History](#-version-history)

</div>

---

## 📖 Overview

**MetroCycle** is a full-stack demand forecasting and fleet capacity planning system for bike-share operations.

Bike-share operators face a constant balancing act: too few bikes means lost rides and stranded commuters, while overstocking ties up fleet capital and clogs docks. MetroCycle validates daily rental history against strict Pandera data contracts, trains leakage-free baseline and scikit-learn forecasting models, and translates multi-step demand projections (`7`, `14`, or `30` days) into **daily fleet coverage unit plans** across operational scenarios—surfaced through a FastAPI backend and an interactive Next.js dashboard with live client CSV upload.

### The problem it solves

| Without MetroCycle | With MetroCycle |
|---|---|
| Fleet sizing by gut feeling | Daily coverage units driven by causal multi-step forecasts |
| Silent date-format (`DD-MM` vs `MM-DD`) and dtype bugs | Strict Pandera `DAY_SCHEMA` (`coerce=False`, `strict=True`) at ingestion |
| Model metrics inflated by temporal leakage | Locked `512 / 109 / 110` chronological split, causal shifts, and validation-only model selection |
| Single point estimate with no operational margin | `Lower (0.90x)`, `Base (1.00x)`, and `Higher (1.10x)` capacity scenarios (`ceil(demand / 250)`) |
| Static notebooks tied to one CSV | Live client CSV upload, live validation/retraining, and one-click reset to sample data |

---

## 📸 Dashboard Preview

### 1. Client Dataset Upload & Forecast Controls
Upload a custom daily CSV (`>= 21` rows, `<= 10 MiB`), retrain models in memory, or reset back to the default sample dataset, then switch horizons (`7 / 14 / 30` days), models, and demand scenarios.

![Client dataset upload and forecast controls](assets/Screenshot%202026-12-01%20223922.png)

### 2. Holdout Accuracy & Dynamic Forecast Chart
View out-of-sample holdout metrics (`MAE`, `RMSE`, `WAPE`) alongside the 60-day observed history and scenario-adjusted forward trajectory (shown here after uploading a 180-day 2024 client CSV where `HistGradientBoosting` achieved **394.9 MAE / 468.7 RMSE / 29.4% WAPE**).

![Holdout metrics and Recharts demand forecast](assets/Screenshot%202026-12-01%20223950.png)

### 3. Daily Capacity Plan & Fleet Summary
Inspect daily projected demand and required coverage units (`ceil(demand / 250 rentals/unit)`) with total, peak, and daily average unit rollups.

![Daily fleet capacity plan table](assets/Screenshot%202026-12-01%20224024.png)

---

## ✨ Features

- 📈 **Multi-model demand forecasting**: compares `Seasonal Naive`, `7-Day Moving Average`, `Ridge Regression`, and `HistGradientBoosting` over `7`, `14`, and `30`-day recursive horizons
- 🛡️ **Strict Pandera data contracts**: enforces `datetime64[ns]` contiguous daily spacing, `cnt == casual + registered`, exact NumPy `int64`/`float64` dtypes, and explicit `CategoricalDtype` domains (`weathersit` ordered `[1..4]`) with `coerce=False`
- 🧭 **Zero-leakage chronological splitting**: locked cumulative `70 / 15 / 15` split (`512 / 109 / 110` days on the 731-row UCI dataset), causal `shift(1/7/14)` lags with 14-day warm-up drop, `early_stopping=False` on HGBR, and validation-only model selection
- 🏗️ **Scenario capacity planning**: translates float64 demand forecasts into integer coverage units via `ceil((demand * multiplier) / rentals_per_unit)` across `Lower (0.90x)`, `Base (1.00x)`, and `Higher (1.10x)` plus `200 / 250 / 300` threshold sensitivity
- 📤 **Live client CSV upload & one-click reset**: drag-and-drop CSV upload validated through `metrocycle.data.audit` with HTTP `400` itemized schema feedback, atomic lock-guarded service swap (rollback-safe on invalid files), and instant `POST /api/reset`
- 🎨 **PaperFlow UI**: Next.js 14 App Router dashboard styled with the warm PaperFlow design system ([DESIGN.md](DESIGN.md)), `Inter` + `JetBrains Mono` typography, `tabular-nums` alignment, custom inline SVG logo, and first-load splash screen
- ⚙️ **Config-driven & immutable**: all paths, schema domains, split ratios, model hyperparameters, and capacity rules live in [configs/pipeline.yaml](configs/pipeline.yaml) and load into deeply frozen dataclasses
- ✅ **Quality gates**: **155 automated pytest tests**, Ruff linting (`src`, `backend`, `tests`), Next.js ESLint/TypeScript checks, and GitHub Actions Python CI

---

## 🏛️ Architecture

```
┌──────────────────────┐     ┌───────────────────────────┐     ┌─────────────────────────┐
│  data/raw/day.csv    │ ──▶ │      src/metrocycle       │ ──▶ │        backend/         │
│  (or client CSV via  │     │  • data/audit & split     │     │  FastAPI + Uvicorn      │
│   POST /api/upload)  │     │  • models/baseline,       │     │  @lru_cache + atomic    │
└──────────────────────┘     │    learned, evaluate      │     │  lock-guarded service   │
                             │  • capacity/scenarios     │     └───────────┬─────────────┘
                             │  • pipeline CLI           │                 │ REST JSON
                             └─────────────▲─────────────┘                 ▼
                             ┌─────────────┴─────────────┐     ┌─────────────────────────┐
                             │   configs/pipeline.yaml   │     │        frontend/        │
                             │  frozen PipelineConfig    │     │  Next.js 14 App Router  │
                             └───────────────────────────┘     │  Tailwind + Recharts    │
                                                               └─────────────────────────┘
```

### Repository structure

```
metrocycle-demand-planning/
├── .github/workflows/
│   └── python-ci.yml             # CI: Python 3.12, Ruff, Pytest, pipeline smoke check
├── .agents/                      # Multi-agent architect/implementer/verifier definitions & skills
├── .vscode/                      # Shared editor settings
├── archive/v1_internship/        # Original v1 internship sprint deliverables (preserved)
├── assets/                       # Exported PNG logo & dashboard screenshots
├── backend/
│   ├── main.py                   # FastAPI app, lifespan, CORS, and REST endpoints
│   ├── schemas.py                # Frozen Pydantic request/response contracts
│   └── service.py                # Cached MetroCycleService, atomic CSV retraining & reset
├── configs/
│   └── pipeline.yaml             # Locked paths, schema domains, split, models & capacity rules
├── data/raw/
│   └── day.csv                   # Committed UCI Capital Bikeshare daily dataset (731 rows)
├── frontend/
│   ├── app/                      # Next.js 14 App Router (layout.tsx, page.tsx, globals.css)
│   ├── components/               # Logo, SplashScreen, UploadPanel, ControlPanel, MetricCard, Chart, CapacityTable
│   ├── lib/api.ts                # Typed fetch & FormData API client with AbortSignal
│   └── tailwind.config.ts        # PaperFlow color, typography & radius tokens
├── reports/                      # Deterministic pipeline outputs (metrics.json, forecast.csv)
├── src/metrocycle/
│   ├── config.py                 # Frozen YAML config loader anchored via pyproject.toml
│   ├── pipeline.py               # End-to-end CLI orchestrator (`python -m metrocycle.pipeline`)
│   ├── data/                     # audit.py (Pandera DAY_SCHEMA), split.py (chronological_split)
│   ├── models/                   # baseline.py, learned.py (Ridge, HGBR), evaluate.py (MAE/RMSE/WAPE)
│   └── capacity/                 # scenarios.py (CapacityPlan, coverage units, threshold sensitivity)
├── tests/                        # 155 pytest tests across 8 modules (audit, split, config, metrics, models, capacity, pipeline, api)
├── DESIGN.md                     # PaperFlow Design Layout specification
├── Makefile                      # Developer shortcuts (pipeline, backend, frontend, test, lint)
├── pyproject.toml                # Editable `src/` package metadata & Ruff configuration
├── requirements.txt              # Python dependencies
└── README.md
```

---

## 📊 Model Performance

### Default Benchmark — UCI Capital Bikeshare (`data/raw/day.csv`, 731 days: `2011-01-01` to `2012-12-31`)

All four models are evaluated under the locked chronological split (`512` train: `2011-01-01`–`2012-05-26`, `109` validation: `2012-05-27`–`2012-09-12`, `110` holdout test: `2012-09-13`–`2012-12-31`) using fixed-origin recursive multi-step forecasting (zero future target or weather leakage). Model selection uses **lowest validation WAPE only**.

| Model | Val MAE | Val RMSE | Val WAPE | Holdout Test MAE | Holdout Test RMSE | Holdout Test WAPE |
|---|---:|---:|---:|---:|---:|---:|
| **`moving_average_7`** *(Val Winner)* | **928.7** | **1,066.6** | **13.74%** | 1,989.5 | 2,653.6 | 35.83% |
| `seasonal_naive` | 1,239.7 | 1,478.4 | 18.35% | 2,215.8 | 2,845.5 | 39.91% |
| `ridge` | 1,844.5 | 2,059.1 | 27.30% | **1,839.0** | **2,024.4** | **33.12%** |
| `hgbr` (`HistGradientBoosting`) | 1,872.1 | 2,106.2 | 27.71% | 2,183.3 | 2,434.2 | 39.32% |

> **Why holdout test WAPE rises across all models on `2012-09-13`–`2012-12-31`:** the 110-day fixed-origin holdout spans the autumn-to-winter seasonal drop plus the **Hurricane Sandy anomaly (Oct 29–30, 2012)** without using ex-post weather features or revealing future targets during recursive rollout. On shorter/custom client series with strong weekly structure (such as the 180-day 2024 client upload shown in the screenshots above), `HistGradientBoosting` is automatically selected (**394.9 MAE / 468.7 RMSE / 29.4% WAPE**).

---

## 🔌 API Reference

| Method & Endpoint | Query / Body | Response |
|---|---|---|
| `GET /api/health` | — | `{"status": "ok"}` |
| `GET /api/forecast` | `horizon={7\|14\|30}`, `model={seasonal_naive\|moving_average_7\|ridge\|hgbr}`, `scenario={lower\|base\|higher}` | `historical` (up to 60 days), scenario-adjusted `forecast`, holdout `metrics` (`mae`, `rmse`, `wape`) |
| `GET /api/capacity` | `horizon={7\|14\|30}`, `scenario={lower\|base\|higher}`, `model=...` | Daily `rows` (`date`, `forecast_demand`, `units_required`) + sliced `summary` |
| `POST /api/upload` | `multipart/form-data` field `file` (`.csv`, `>= 21` rows, `<= 10 MiB`) | `200 OK` retrained dataset metadata or `400 Bad Request` with itemized Pandera/schema `errors[]` |
| `POST /api/reset` | — | `200 OK` reverting immediately to the default cached `data/raw/day.csv` service |

---

## 🧰 Tech Stack

| Layer | Technology |
|---|---|
| Core Package | Python 3.10+ (`3.12` in CI), `src/metrocycle`, PyYAML, Pandera |
| Forecasting & ML | scikit-learn (`HistGradientBoostingRegressor`, `Ridge`), pandas, NumPy |
| Backend API | FastAPI (`>=0.115`), Uvicorn (`>=0.30`), Pydantic v2, `python-multipart` |
| Frontend | Next.js `14.2.15` (App Router), React `18.3.1`, TypeScript `5.6.3`, Tailwind CSS `3.4.14`, Recharts `2.13.3` |
| Design System | PaperFlow tokens ([DESIGN.md](DESIGN.md)) — `#FDFBF7` / `#F7F4EB` / `#E65C00`, `Inter` + `JetBrains Mono` |
| Quality & Testing | Ruff, Pytest (`155` tests), HTTPX (`TestClient`), ESLint (`next/core-web-vitals`) |
| CI/CD | GitHub Actions ([.github/workflows/python-ci.yml](.github/workflows/python-ci.yml)) |

---

## 🚀 Quick Start

### Prerequisites

- **Python 3.10+** (3.12 recommended)
- **Node.js 20+** and **npm**
- **Git**
- **GNU Make** *(optional—see the Windows note below)*

### 1. Clone the repository

```bash
git clone https://github.com/cmd-Aditya/metrocycle-demand-planning.git
cd metrocycle-demand-planning
```

### 2. Create a virtual environment & install Python dependencies

```bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows (PowerShell)
.venv\Scripts\Activate.ps1

pip install -r requirements.txt
pip install -e ".[dev]"
```

### 3. Verify the sample dataset

The UCI Capital Bikeshare daily dataset is already committed at `data/raw/day.csv` (`731` rows, `dteday` in `DD-MM-YYYY` format, plus `season`, `yr`, `mnth`, `holiday`, `weekday`, `workingday`, `weathersit`, `temp`, `atemp`, `hum`, `windspeed`, `casual`, `registered`, `cnt`). No manual download is required to run locally or in CI.

### 4. Start the FastAPI backend

```bash
uvicorn backend.main:app --reload
```

Confirm it is healthy:

```bash
curl http://localhost:8000/api/health
# {"status":"ok"}
```

*(Configure `CORS_ORIGINS` or `CORS_ORIGIN_REGEX` environment variables if deploying the frontend to a remote origin such as Vercel.)*

### 5. Start the Next.js frontend

In a second terminal:

```bash
cd frontend
npm install
npm run dev
```

Open **http://localhost:3000** in your browser. The frontend calls `NEXT_PUBLIC_API_URL` (defaulting to `http://localhost:8000`).

### 6. Run the batch pipeline CLI (optional)

Generate deterministic `reports/metrics.json` and `reports/forecast.csv`:

```bash
python -m metrocycle.pipeline --output-dir reports
```

---

## 🧪 Development

Run the same checks enforced by CI and the [Makefile](Makefile):

```bash
make lint      # ruff check src backend tests
make test      # python -m pytest tests/ -q
make pipeline  # python -m metrocycle.pipeline
make backend   # uvicorn backend.main:app --reload
make frontend  # cd frontend && npm run dev
```

Frontend lint & production build:

```bash
npm --prefix frontend run lint
npm --prefix frontend run build
```

### 🪟 Running on Windows

GNU Make is not installed by default on Windows. Either install it (`choco install make` or `scoop install make`) or run the underlying commands directly:

```powershell
ruff check src backend tests
python -m pytest tests/ -q
python -m metrocycle.pipeline --output-dir reports
uvicorn backend.main:app --reload
cd frontend; npm run dev
```

---

## 🗺️ Roadmap

### ✅ Done
- [x] Modular, editable-installable Python package (`src/metrocycle`)
- [x] Strict Pandera `DAY_SCHEMA` data contracts and leakage-free `512 / 109 / 110` chronological split
- [x] Baseline (`Seasonal Naive`, `MA7`) and learned (`Ridge`, `HistGradientBoosting`) recursive forecasters
- [x] Config-driven capacity scenario engine (`Lower 0.90x`, `Base 1.00x`, `Higher 1.10x` + `200 / 250 / 300` sensitivity)
- [x] FastAPI backend with `@lru_cache`, live client CSV upload (`POST /api/upload`), and one-click reset (`POST /api/reset`)
- [x] Next.js 14 App Router dashboard styled with the PaperFlow design system, Recharts, inline SVG logo, and splash screen
- [x] 155 automated pytest tests, Ruff linting, and GitHub Actions Python CI
- [x] v1 internship deliverables archived in [`archive/v1_internship`](archive/v1_internship)

### 🔄 In progress
- [ ] Frontend CI workflow (`.github/workflows/frontend-ci.yml`) and end-to-end UI tests
- [ ] Persisting custom dataset indicator across browser reloads via `/api/health`

### 🔮 Future implementation
- [ ] **Real-time data ingestion**: streaming trip feeds in place of batch CSV uploads
- [ ] **Exogenous forecast weather & event features**: forecasted temperature/precipitation and local event calendars
- [ ] **Station-level and zone-level forecasting** with hierarchical reconciliation
- [ ] **Rebalancing optimizer**: route and truck-allocation recommendations
- [ ] **Prediction intervals**: conformal / quantile uncertainty bands for risk-calibrated staffing
- [ ] **Dockerized deployment & hosted public demo** (Render backend + Vercel frontend)
- [ ] **Automated retraining** and data/performance drift monitoring

> 💡 Have an idea? [Open an issue](https://github.com/cmd-Aditya/metrocycle-demand-planning/issues) — suggestions are welcome.

---

## 🏷️ Version History

| Version | Status | Description |
|---|---|---|
| **v2.0.0** | 🟢 Current | Full-stack rebuild: `src/metrocycle` package, Pandera contracts, FastAPI backend with live CSV upload/reset, Next.js 14 PaperFlow dashboard, 155 pytest tests, GitHub Actions CI |
| **v1.0.0** | 📦 Archived | Original 7-day data analytics internship sprint, preserved in [`archive/v1_internship`](archive/v1_internship) |

---

## 🤝 Contributing

Contributions, issues, and feature requests are welcome.

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/your-feature`
3. Make your changes and add tests
4. Ensure checks pass: `ruff check src backend tests`, `python -m pytest tests/ -q`, and `npm --prefix frontend run lint`
5. Commit and push: `git commit -m "feat: add your feature"`
6. Open a Pull Request

---

## 👤 Author

**Aditya Mestry** · [@cmd-Aditya](https://github.com/cmd-Aditya)

<div align="center">

⭐ If you find this project useful, consider giving it a star!

</div>
