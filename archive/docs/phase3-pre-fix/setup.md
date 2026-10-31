# Setup Guide

Complete setup instructions for the ML-Based Adaptive Cloud Resource Scheduling
project, covering local development, Docker deployment, and troubleshooting.

---

## Prerequisites

| Requirement    | Minimum Version | Notes                                      |
| -------------- | --------------- | ------------------------------------------ |
| **Python**     | 3.10+           | Required for `match` syntax and `X \| Y` types |
| **Node.js**    | 18+ (LTS)       | Required for frontend; managed via `nvm`    |
| **Git**        | 2.x             | For cloning the repository                  |
| **Docker**     | 24+             | Only required for Docker deployment          |

---

## Option 1: Local Development (Recommended for Development)

### Step 1: Clone the Repository

```bash
git clone <repo-url>
cd ml-cloud-scheduler
```

### Step 2: Install All Dependencies

```bash
make install
```

This command:
1. Creates a Python virtual environment in `.venv/`
2. Installs Python packages: `django`, `djangorestframework`, `django-cors-headers`,
   `python-dotenv`, `numpy`, `pandas`, `scikit-learn`, `joblib`, `statsmodels`,
   `matplotlib`, `seaborn`
3. Installs PyTorch (CPU version) from the official wheel index
4. Installs Node.js packages in `frontend/` via `npm install`

> **Note:** The Makefile sources `nvm` before running `npm`. If you don't have `nvm`
> installed, see [Installing nvm](#installing-nvm) below.

### Step 3: Download Real-World Trace Data (Optional)

```bash
make download-data
```

Downloads and processes the Bitbrains GWA-T-12 fastStorage trace. The
raw files are stored under `datasets/raw/` and processed files under
`datasets/processed/`.

### Step 4: Train ML Models

```bash
make train
```

Trains all 5 models sequentially:
1. **GBR** (Gradient Boosting Regressor)
2. **LSTM** (Long Short-Term Memory network)
3. **ARIMA** (per-channel, AIC grid search)
4. **Combined** (LSTM + ARIMA ensemble)
5. **Anomaly Detector** (Isolation Forest + Z-Score)

Model artifacts are saved to the repository-level `models/` directory.

> **Tip:** Training takes approximately 2–5 minutes depending on your hardware.
> Set `SKIP_TRAINING=1` to bypass training in Docker/CI.

### Step 5: Run Database Migrations

```bash
make migrate
```

### Step 6: Start the Application

```bash
# Start both backend and frontend
make dev

# Or start them separately:
source .venv/bin/activate
cd backend
python manage.py runserver 8000

# In a second terminal:
cd frontend
npm run dev
```

**Access the application:**
- Frontend dashboard: http://localhost:5173
- Backend API: http://localhost:8000/api/

### Step 7: Verify Setup

```bash
make test-api
```

This runs a smoke test against all API endpoints.

### Step 8: Run the Phase 3 model evaluation

```bash
source .venv/bin/activate
python scripts/evaluate_phase3.py
```

The evaluator uses the Bitbrains trace and compares persistence,
moving-average, GBR, LSTM, ARIMA, and Combined forecasts. It reports MAE,
RMSE, R², and P95 absolute error separately for CPU, memory, network, and disk
at horizons 1–5. Results are written to `outputs/phase3/`.

See [PHASE_3_EVALUATION.md](PHASE_3_EVALUATION.md) before using the output as
final research evidence.

---

## Option 2: Docker Deployment

```bash
git clone <repo-url>
cd ml-cloud-scheduler
docker compose up --build
```

**Services:**
| Service     | Port  | Description                                |
| ----------- | ----- | ------------------------------------------ |
| **trainer** | —     | Runs `model/train_all.py` once, then exits |
| **backend** | 8000  | Django REST API                             |
| **frontend**| 3000  | Production React build                      |

> **Note:** In Docker, the frontend runs on port **3000** (not 5173).
> The trainer container writes model artifacts to a shared volume.

---

## Installing nvm

The Makefile uses `nvm` (Node Version Manager) to manage Node.js. If you don't
have it installed:

### Option A: Official Installer (Recommended)

```bash
curl -o- https://raw.githubusercontent.com/nvm-sh/nvm/v0.40.3/install.sh | bash
source ~/.bashrc   # or ~/.zshrc
nvm install --lts
nvm use --lts
```

### Option B: Included Helper Script

```bash
./install_nvm.sh
source ~/.bashrc
nvm install --lts
```

---

## Environment Variables

| Variable         | Default                        | Description                    |
| ---------------- | ------------------------------ | ------------------------------ |
| `VITE_API_URL`   | `http://localhost:8000/api`    | Frontend → backend API URL     |
| `MPLBACKEND`     | (unset)                        | Set to `Agg` for headless plots|
| `SKIP_TRAINING`  | `0`                            | Set to `1` to skip training    |

---

## Makefile Targets Reference

| Target            | Description                                          |
| ----------------- | ---------------------------------------------------- |
| `make help`       | Show all available targets                            |
| `make install`    | Create venv, install Python + Node dependencies       |
| `make train`      | Train all 5 ML models                                |
| `make download-data` | Download/process the Bitbrains trace dataset       |
| `make migrate`    | Run Django database migrations                        |
| `make backend`    | Start Django server on port 8000                      |
| `make frontend`   | Start Vite dev server on port 5173                    |
| `make dev`        | Start both backend and frontend                       |
| `make docker-up`  | Build and run all Docker services                     |
| `make docker-down`| Stop Docker services                                  |
| `make test-api`   | Smoke-test all API endpoints                          |
| `make clean`      | Remove `__pycache__`, `.pyc`, and build artifacts     |

---

## Troubleshooting

### `nvm: command not found`
Source your shell profile after installing nvm:
```bash
source ~/.bashrc  # or ~/.zshrc
```

### PyTorch installation fails
The Makefile installs CPU-only PyTorch. If you need GPU support:
```bash
pip install torch --index-url https://download.pytorch.org/whl/cu121
```

### ARIMA training is slow
ARIMA performs a grid search over 32 order combinations per resource channel.
This is expected. The search is limited to `p∈[0,3], d∈[0,1], q∈[0,3]` and
walk-forward validation is capped at 300 steps.

### Frontend can't reach backend
Ensure the backend is running on port 8000 and CORS is configured.
Check `VITE_API_URL` if using a custom backend URL.

### Models not found errors
Run `make train` to train all models before using prediction endpoints.
