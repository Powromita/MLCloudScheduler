# ML-Based Adaptive Cloud Resource Scheduling

<div align="center">

**A multi-resource forecasting and adaptive scheduling research project**

*LSTM · ARIMA · Gradient Boosting · Ensemble · Anomaly Detection*

*CPU · Memory · Network I/O · Disk I/O*

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://python.org)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-red.svg)](https://pytorch.org)
[![React 19](https://img.shields.io/badge/React-19-61DAFB.svg)](https://react.dev)
[![Django](https://img.shields.io/badge/Django-REST-green.svg)](https://www.django-rest-framework.org)

</div>

---

## Overview

This project implements an **ML-based adaptive cloud resource scheduler** that
proactively scales compute resources by forecasting workload demand across
four resource dimensions: **CPU utilisation**, **memory consumption**,
**network I/O throughput**, and **disk I/O throughput**.

It compares a **predictive ML-based scheduler** against a traditional
**reactive threshold-based scheduler** (mirroring AWS/GCP autoscaler behaviour)
across contiguous slices of the **Bitbrains GWA-T-12 Cloud Benchmark**.

### Key Features

- **4 Forecasting Models** — GBR, LSTM, ARIMA, and a per-resource adaptive
  LSTM+ARIMA ensemble (overall $R^2 \approx 0.978$)
- **Anomaly Detection** — Dual-strategy (Rolling Z-Score + Isolation Forest)
  with proactive scheduler margin adjustment
- **Real-World Dataset** — Bitbrains GWA-T-12 fastStorage trace with 11 source
  columns normalized to CPU, memory, network, and disk telemetry
- **Full-Stack Dashboard** — React + Vite frontend with interactive charts,
  model training, Bitbrains model comparison, scheduler comparison, and
  statistical validation
- **Django REST API** — Complete backend with simulation, ML model management,
  scheduler comparison, metrics, and anomaly endpoints
- **Phase 3 Evaluation** — Chronological holdout comparison of persistence,
  moving-average, GBR, LSTM, ARIMA, and Combined forecasts using MAE, RMSE,
  R², and P95 error per resource and forecast horizon

---

## Quick Start

### Docker (Recommended)

```bash
git clone <repo-url>
cd ml-cloud-scheduler
docker compose up --build
```

| Service    | URL                    |
| ---------- | ---------------------- |
| Frontend   | http://localhost:3000   |
| Backend API| http://localhost:8000   |

### Local Development

```bash
# Install all dependencies (Python + Node)
make install

# Download real-world trace datasets
make download-data

# Train all ML models
make train

# Run database migrations
make migrate

# Start both backend and frontend
make dev
```

| Service    | URL                    |
| ---------- | ---------------------- |
| Frontend   | http://localhost:5173   |
| Backend API| http://localhost:8000   |

> **Prerequisites:** Python 3.10+, Node.js 18+ (via `nvm`), Git.
> See [docs/setup.md](docs/setup.md) for detailed instructions.

---

## Project Structure

```
ml-cloud-scheduler/
├── model/                          # ML pipeline package and training entrypoints
│   ├── workload_generator.py       #   Synthetic & real-world workload generation
│   ├── lstm_model.py               #   Multi-resource LSTM forecaster
│   ├── arima_model.py              #   Per-channel ARIMA forecaster
│   ├── combined_model.py           #   Adaptive LSTM+ARIMA ensemble
│   ├── anomaly_detector.py         #   Z-Score + Isolation Forest detector
│   ├── predictive_scheduler.py     #   ML-based proactive scheduler
│   ├── reactive_scheduler.py       #   Threshold-based reactive scheduler
│   ├── metrics_collector.py        #   Per-step simulation metrics
│   ├── inference.py                #   Unified prediction interface
│   ├── evaluate.py                 #   Scheduler comparison runner
│   ├── train_all.py                #   Master training pipeline
│   ├── train_gbr.py                #   GBR training script
│   ├── train_lstm.py               #   LSTM training script
│   ├── train_arima.py              #   ARIMA training script
│   └── README.md                   #   Model directory documentation
├── data/                           #   Bitbrains loader package
│   └── bitbrains_loader.py         #   Bitbrains GWA-T-12 loader
├── datasets/
│   ├── raw/                        #   Raw 11-column Bitbrains exports
│   └── processed/                  #   Normalized four-resource arrays
├── models/                         #   Trained model artifacts
├── scripts/                        #   Operational scripts and utilities
│   ├── evaluate_phase3.py          #   Chronological forecasting evaluator
│   └── README.md                   #   Script documentation
├── backend/                        # Django REST API
│   └── (simulation, scheduler, ml_model, metrics, evaluation, anomaly)
├── frontend/                       # React + Vite dashboard
│   ├── src/
│   │   ├── App.jsx                 #   Router & layout
│   │   ├── components/Sidebar.jsx  #   Navigation sidebar
│   │   ├── pages/                  #   10 page components
│   │   ├── charts/                 #   5 chart components
│   │   ├── services/api.js         #   API service layer
│   │   └── styles/global.css       #   Dark-theme styling
│   └── package.json
├── tests/                          # Automated unit test suite
│   ├── test_model/                 #   ML pipeline unit tests
│   │   ├── test_workload_generator.py
│   │   ├── test_anomaly_detector.py
│   │   ├── test_arima_model.py
│   │   ├── test_lstm_model.py
│   │   ├── test_combined_model.py
│   │   ├── test_metrics_collector.py
│   │   ├── test_reactive_scheduler.py
│   │   ├── test_predictive_scheduler.py
│   │   ├── test_inference.py
│   │   ├── test_evaluate.py
│   │   ├── test_train_scripts.py
│   │   └── test_trace_loaders.py
├── docs/                           # Documentation
│   ├── PHASE_3_EVALUATION.md       #   Forecast evaluation protocol
│   ├── architecture.md             #   System architecture & diagrams
│   ├── models.md                   #   ML model documentation
│   ├── api.md                      #   REST API reference
│   ├── frontend.md                 #   Frontend documentation
│   ├── setup.md                    #   Setup & installation guide
│   ├── scheduling.md               #   Scheduling algorithms
│   └── workload_generation.md      #   Workload generation system
├── outputs/                        # Generated PNGs (git-ignored)
├── Makefile                        # Build & run commands
├── requirements.txt                # Python dependencies
└── README.md                       # This file
```

---

## ML Models

| Model        | Architecture                                           | Input       | Output     |
| ------------ | ------------------------------------------------------ | ----------- | ---------- |
| **GBR**      | MultiOutputRegressor(GradientBoostingRegressor)         | 20×4 → 80   | 5×4 → 20   |
| **LSTM**     | LSTM(2-layer, 128) → BatchNorm → FC(128→64→20)         | (20, 4)     | (5, 4)     |
| **ARIMA**    | Per-channel ARIMA with AIC grid search                  | time series  | (5, 4)     |
| **Combined** | Adaptive LSTM+ARIMA ensemble (per-resource weights)     | (20, 4)     | (5, 4)     |
| **Anomaly**  | Rolling Z-Score + Isolation Forest                      | (1, 4)      | bool       |

All forecasting models use a **window of 20 steps** and predict **5 steps ahead**
across **4 resource dimensions** (CPU, memory, network I/O, disk I/O).

> See [docs/models.md](docs/models.md) for detailed architecture documentation.

---

## Scheduling Algorithms

| Scheduler     | Strategy     | Scale-Up Trigger                    | Scale-Down Trigger           |
| ------------- | ------------ | ----------------------------------- | ---------------------------- |
| **Reactive**  | Threshold    | Any resource >80% for 2 steps       | All <40% for 5 steps         |
| **Predictive**| ML forecast  | Forecasted resource >65% + anomaly  | All forecasted <30%          |

The predictive scheduler features:
- **5-step ahead forecasting** via the Combined ensemble model
- **Anomaly-aware threshold adjustment** (−10% during anomalies)
- **Rate-of-change spike detection** for immediate response to sudden surges

> See [docs/scheduling.md](docs/scheduling.md) for algorithm details.

---

## API Endpoints

| Method | Endpoint                        | Description                          |
| ------ | ------------------------------- | ------------------------------------ |
| POST   | `/api/simulation/generate/`     | Generate a workload simulation run    |
| GET    | `/api/simulation/runs/`         | List simulation runs                  |
| POST   | `/api/ml/train/`                | Train model(s)                        |
| GET    | `/api/ml/status/`               | Model readiness & metrics             |
| POST   | `/api/ml/predict-all/`          | Run all models on input data          |
| POST   | `/api/ml/compare-models/`       | Live model comparison                 |
| POST   | `/api/scheduler/compare/`       | Reactive vs predictive comparison     |
| GET    | `/api/metrics/summary/`         | Aggregated metrics                    |
| GET    | `/api/anomaly/summary/`         | Anomaly detection summary             |

> See [docs/api.md](docs/api.md) for full request/response documentation.

---

## Makefile Targets

| Target             | Description                                           |
| ------------------ | ----------------------------------------------------- |
| `make install`     | Create venv, install Python + Node dependencies        |
| `make train`       | Train all 5 ML models                                  |
| `make download-data` | Download/process the Bitbrains trace dataset       |
| `make migrate`     | Run Django database migrations                         |
| `make dev`         | Start backend (:8000) + frontend (:5173)               |
| `make docker-up`   | Build and run Docker composition                       |
| `make docker-down` | Stop Docker services                                   |
| `make test`        | Run all unit tests (ML pipeline, Django backend, Frontend) |
| `make test-api`    | Smoke-test all API endpoints                           |
| `make clean`       | Remove `__pycache__` and build artifacts               |

---

## Documentation

| Document                                              | Description                          |
| ----------------------------------------------------- | ------------------------------------ |
| [docs/architecture.md](docs/architecture.md)           | System architecture & diagrams       |
| [docs/models.md](docs/models.md)                      | ML model documentation               |
| [docs/api.md](docs/api.md)                            | REST API reference                   |
| [docs/frontend.md](docs/frontend.md)                  | Frontend documentation               |
| [docs/setup.md](docs/setup.md)                        | Setup & installation guide           |
| [docs/scheduling.md](docs/scheduling.md)              | Scheduling algorithms                |
| [docs/workload_generation.md](docs/workload_generation.md) | Workload generation system     |
| [model/README.md](model/README.md)                    | Model directory overview             |
| [data/README.md](data/README.md)                      | Data directory & trace loader        |

---

## Tech Stack

| Layer      | Technologies                                                    |
| ---------- | --------------------------------------------------------------- |
| **ML**     | PyTorch, scikit-learn, statsmodels, NumPy, Pandas                |
| **Backend**| Django, Django REST Framework, django-cors-headers               |
| **Frontend**| React 19, Vite 8, Chart.js, react-router-dom, Axios            |
| **DevOps** | Docker Compose, Makefile, nvm                                    |

---

## Data Source

- **Bitbrains GWA-T-12** — Business-critical VM telemetry from the fastStorage
  track ([source](https://atlarge-research.com/gwa-t-12/))

> Use `make download-data` to regenerate the processed trace files under
> [`data/`](data/).

---

## License

This is a research project — Major Project 2026.
