# Setup

## Requirements

* Git
* Python **3.12+** (Django 6)
* Node.js 20+ (with npm)
* `make` (Linux/macOS/WSL; on native Windows use the commands under "Without `make`")
* ~1 GB disk for the virtual environment (CPU-only PyTorch)

## Get the code

```bash
git clone https://github.com/Floyd-Pinto/MLCloudScheduler.git
cd MLCloudScheduler
```

## Run it (Linux, macOS, WSL)

```bash
make install     # .venv + requirements.txt (CPU PyTorch) + frontend packages
make migrate     # create/update backend/db.sqlite3
make dev         # backend :8000 + frontend :5173
```

Open **http://localhost:5173** for the dashboard (the API is on
http://localhost:8000/api; `curl http://localhost:8000/api/health/` should
report every model as ready). Stop both with Ctrl+C.

The trained models (`models/`), the processed traces (`datasets/processed/`)
and the experiment results (`outputs/experiments/`) are in the repository, so
the dashboard works straight away.

To regenerate everything from scratch:

```bash
make data          # downloads the 134 MB archive once; prepares 100 training + 30 evaluation VMs
make train         # ~20 min with a CUDA GPU (~1.5 h CPU only; 3 CNN-BiLSTM seeds on 101 VMs dominate)
make experiments   # ~10 min (JOBS=6 parallel workers; e.g. make experiments JOBS=2)
make ablation      # ~10 min with a GPU; retrains 6 CNN-BiLSTM variants
# or: make reproduce
```

Without `make`:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
(cd backend && python manage.py migrate && python manage.py runserver)   # terminal 1: API on :8000
(cd frontend && npm install && npm run dev)                              # terminal 2: dashboard on :5173
```

On Windows, activate with `.venv\Scripts\activate`.

## NVIDIA GPU (optional, recommended for training)

The default install uses CPU-only PyTorch (small download, runs anywhere).
With an NVIDIA GPU:

```bash
make install-gpu      # CUDA 12.8 build of torch 2.11.0 (~3 GB download)
```

The CNN-BiLSTM then trains and predicts on the GPU automatically; everything
else is unchanged. Force the CPU with `ML_DEVICE=cpu`. Parallel experiment
workers always forecast on the CPU so they don't contend for one GPU.

## Windows

**Recommended: WSL2 (Ubuntu).** Everything above works unchanged, including
`make`, and the NVIDIA GPU works in WSL2 with the normal Windows NVIDIA
driver: `wsl --install -d Ubuntu`, clone the repo inside WSL (not under
`/mnt/c`, which is slow), then `make install` and `make install-gpu`.

**Native Windows (PowerShell)**, without `make`:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\activate
pip install "torch==2.11.0+cu128" --index-url https://download.pytorch.org/whl/cu128   # or the CPU build
pip install -r requirements.txt
cd backend; python manage.py migrate; python manage.py runserver   # API on :8000
# second terminal
cd frontend; npm install; npm run dev                              # dashboard on :5173
```

Script equivalents of the make targets:

| Target | Command |
|---|---|
| `make train` | `python model/train_all.py` |
| `make experiments` | `python scripts/run_experiments.py --jobs 6` |
| `make ablation` | `python scripts/run_ablation.py --jobs 3 --threads 2` |
| `make paper` | `python scripts/benchmark_models.py` then `python scripts/export_paper.py` |
| `make test-ml` | `python -m unittest discover tests/test_model` |

Line endings are fixed by `.gitattributes`, so a Windows clone keeps the
shell scripts and Makefile working.

## Docker

```bash
docker compose up --build                    # uses the models shipped in models/
SKIP_TRAINING=0 docker compose up --build    # retrain first
```

| Service | URL |
|---|---|
| Frontend | http://localhost:3000 |
| API | http://localhost:8000/api |

## Tests

```bash
make test          # all three suites
make test-ml       # research core (tests/test_model)
make test-backend  # Django
make test-frontend # Vitest
make test-api      # smoke test against a running backend
```

## Troubleshooting

| Problem | Fix |
|---|---|
| Dashboard shows "Backend offline" | Start the API (`make backend` or `make dev`) and check `curl http://localhost:8000/api/health/`. If the API runs elsewhere, set `VITE_API_URL` before `npm run dev`. |
| Port 8000 or 5173 already in use | Stop the other process, or run `python manage.py runserver 8001` / `npx vite --port 5174` (then set `VITE_API_URL` to match). |
| `npm: command not found` in `make` | Install Node.js 20+ (or nvm); the Makefile loads nvm automatically if it is in `~/.nvm`. |
| A model shows as not ready | The repository ships trained models in `models/`; if they were deleted, run `make train`. |
| `make data` download fails or stops | It resumes on the next run. Or download the archive manually and set `BITBRAINS_ZIP` to its path. |
| CUDA not used | Run `make install-gpu`, then check `python -c "import torch; print(torch.cuda.is_available())"`. `ML_DEVICE=cpu` forces the CPU. |
| Training job returns 409 | Another background job is running; wait for it (`GET /api/jobs/`). |

## Configuration

| Variable | Default | Used by |
|---|---|---|
| `DJANGO_SECRET_KEY` | dev key | backend |
| `DJANGO_DEBUG` | `True` | backend |
| `ALLOWED_HOSTS` | `localhost,127.0.0.1` | backend |
| `VITE_API_URL` | `http://localhost:8000/api` | frontend |
| `BITBRAINS_ZIP` | `datasets/cache/gwa_t_12_fastStorage.zip` | data loader |
| `SKIP_TRAINING` | `0` (CLI), `1` (Docker) | `train_all.py` |
| `TRAIN_JOBS` | `1` | parallel workers for validation-based model selection |
| `ML_MODEL_DIR` | `models/` | where models are written/read (e.g. a staging folder) |
| `REUSE_TRAINED` | empty | e.g. `gbr,lstm`: `train_all.py` reuses those saved models instead of refitting |
