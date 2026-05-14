# ML-Based Adaptive Cloud Resource Scheduling

This repository implements a multi-resource (CPU, Memory, Network I/O) forecasting
and scheduling research project with a full-stack dashboard (React + Django),
model training and inference (PyTorch, statsmodels, scikit-learn), and data
processing utilities for real-world cluster traces (Google + Alibaba).

This README has been updated to reflect the current repository state (May 2026):

- Canonical real-trace data and synthetic predictive/reactive CSVs live under `model/data/`.
- Top-level `data/` CSVs (duplicates) were removed — please use `model/data/`.
- `install_nvm.sh` is included for convenience; the project Makefile expects `nvm`.

Overview and quick commands are below.

---

## Quick Start (Docker — recommended)

Build and run all services (trainer → backend → frontend):

```bash
git clone <repo-url>
cd ml-cloud-scheduler
docker compose up --build
```

Services:
- Backend API: http://localhost:8000/
- Frontend (Docker): http://localhost:3000/  (note: local dev uses Vite on 5173)

The trainer container runs `model/train_all.py` once and writes artifacts to
`model/saved_models/` which are mounted into the backend.

---

## Developer Setup (local, non-docker)

Prereqs: Python 3.10+, git, (optional) `nvm`/Node.js for frontend development.

To install and run locally:

```bash
# Create venv and install Python deps + frontend packages
make install

# Download real trace datasets (saved under model/data/)
make download-data

# Run DB migrations
make migrate

# Start backend only
make backend

# Start frontend in dev mode (requires Node via nvm)
make frontend

# Or start both for local dev
make dev
```

Notes on Node/npm and `nvm`:
- The Makefile uses a `NODE` prefix that sources `$$HOME/.nvm/nvm.sh` before `npm`.
- If you don't have `nvm`, you can install it using the provided `install_nvm.sh` or
    via the upstream installer:

```bash
# Option A (recommended): install nvm upstream
curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.3/install.sh | bash
nvm install --lts
nvm use --lts

# Option B: run the included helper (this clones nvm into $HOME/.nvm)
./install_nvm.sh
```

After installing Node, run `make frontend` to start the Vite dev server (port 5173).

---

## Where data lives

- Canonical dataset and trace loaders: `model/data/`.
    - `model/data/google_trace_sample.npy` and `model/data/google_trace_sample.csv`
    - `model/data/alibaba_trace_sample.npy` and `model/data/alibaba_trace_sample.csv`
    - Pattern CSVs (predictive/reactive) are under `model/data/` (used for experiments).
- Use `make download-data` to refresh or generate these files; the loaders will
    attempt to download the real traces and fallback to synthetic data if needed.

Note: the previous top-level `data/` CSV copies were removed to avoid duplication.

---

## Project layout (condensed)

- `model/` — ML pipeline, trainers, `model/data/`, `model/saved_models/`
    - `model/data/` — processed real traces and experiment CSVs (canonical)
    - `model/saved_models/` — trained model binaries
- `backend/` — Django REST API and apps (`simulation`, `scheduler`, `ml_model`, `metrics`, `evaluation`, `anomaly`)
- `frontend/` — React + Vite dashboard (src under `frontend/src/`)
- `outputs/` — generated PNGs (git-ignored except `.gitkeep`)
- `docs/` — project documentation (API, architecture, setup, models)

---

## Makefile targets (most useful)

- `make install` — create Python venv and install Python + Node deps (uses nvm)
- `make download-data` — download/prepare Google and Alibaba traces
- `make train` — train all models locally (`model/train_all.py`)
- `make migrate` — run Django migrations
- `make dev` — run backend (`:8000`) and frontend dev server (`:5173`) locally
- `make docker-up` / `make docker-down` — manage Docker composition

---

## API (short list)

- `POST /api/simulation/generate/` — generate and persist a workload run
- `GET  /api/simulation/runs/` — list workload runs
- `POST /api/ml/train/` — train a model or all models
- `GET  /api/ml/status/` — model readiness + metrics
- `POST /api/ml/compare-models/` — run live comparison across models
- `POST /api/scheduler/compare/` — run reactive vs predictive scheduler comparison

See `docs/API.md` for full request/response examples.

---

## Housekeeping & cleanup performed

- Removed duplicated report PDFs and generated PNGs from `outputs/`.
- Removed duplicate CSVs from the repository root `data/` and consolidated canonical copies under `model/data/`.
- Suppressed excessive ARIMA convergence warnings and added a safer ARIMA fit helper in `model/arima_model.py`.

If you'd like, I can:
- Merge and simplify overlapping docs in `docs/` (e.g., combine INTERNAL_DOCs into a single evolution note).
- Add a small `data/README.md` in `model/data/` documenting the CSV file naming and how to regenerate them.
