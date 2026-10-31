# Architecture

```mermaid
flowchart LR
  subgraph Data
    Z[(Bitbrains archive)] --> L[data/bitbrains_loader.py]
    L --> P[(datasets/processed\nVM 193 · 100 training VMs · 30 evaluation VMs)]
  end
  subgraph Research core — model/
    P --> S[data_split.py\n70/10/20]
    S --> T[train_all.py\nNLinear · GBR · ARIMA · CNN-BiLSTM × 3 seeds · adaptive ensemble · anomaly]
    T --> M[(models/)]
    M --> I[inference.py]
    I --> E[forecast_eval.py]
    I --> SC[schedulers + simulation.py]
    E --> X[experiments.py]
    SC --> X
  end
  X --> R[scripts/run_experiments.py] --> O[(outputs/experiments\nsummary.json · ablation.json · CSV · PNG)]
  T --> AB[scripts/run_ablation.py] --> O
  subgraph Backend — Django REST
    API[ml_model · scheduler · evaluation\nsimulation · metrics · anomaly]
  end
  I --> API
  SC --> API
  O --> API
  API --> DB[(SQLite)]
  API --> FE[React dashboard]
```

## Layers

| Layer | Where | Responsibility |
|---|---|---|
| Data | `data/` | Download and normalise Bitbrains traces; pick the training-pool and evaluation VMs (disjoint). |
| Research core | `model/` | Split, models, metrics, schedulers, simulator, experiments. It has no Django dependency, so it is usable from scripts and tests. |
| Experiments | `scripts/run_experiments.py`, `scripts/run_ablation.py` | Multi-VM study (tables, JSON, figures) and the CNN-BiLSTM ablation. |
| API | `backend/` | Thin Django apps that call the research core and store runs. |
| UI | `frontend/` | React + Vite + Chart.js dashboard. |

**Single source of truth:** `model/config.py` holds the resources, horizon,
history length, split fractions and paths. The backend reads them through
`backend/ml_model/constants.py`, and the frontend mirrors them in
`src/constants/modelConfig.js`.

## Backend apps

| App | Purpose |
|---|---|
| `ml_model` | Training, status, prediction, model comparison, multi-VM validation, experiment results and figures. |
| `scheduler` | Reactive, predictive and oracle runs on test-period slices; per-step actions. |
| `evaluation` | Paired reactive-vs-predictive results. |
| `simulation` | Dataset info, trace preview, saved slices. |
| `metrics` | Aggregates over scheduler runs. |
| `anomaly` | Anomaly checks logged during predictive runs. |
| `jobs` | Background jobs for long work (training, multi-VM validation): one worker thread, 202 + polling, stale jobs failed after a restart. Also `/api/health/`. |

## Repository layout

```text
model/            research core (see docs/models.md, docs/scheduling.md)
data/             Bitbrains loader
datasets/         processed traces (+ git-ignored archive cache)
models/           trained artifacts + training_summary.json (training can stage elsewhere with ML_MODEL_DIR)
scripts/          run_experiments.py, run_ablation.py
outputs/          experiments/ — results used by the Results page and the report
backend/          Django project (config/ + 7 apps incl. jobs)
frontend/         React app
tests/test_model/ unit tests for the research core
docs/             documentation
archive/          superseded code, docs and outputs (kept for reference)
```
