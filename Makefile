.PHONY: help install install-gpu data train experiments ablation paper reproduce migrate backend frontend dev \
        docker-up docker-down test test-ml test-backend test-frontend test-api clean

SHELL := /bin/bash
VENV = source .venv/bin/activate &&
NODE = export NVM_DIR="$$HOME/.nvm" && [ -s "$$NVM_DIR/nvm.sh" ] && . "$$NVM_DIR/nvm.sh";
JOBS ?= 6

help:
	@echo ""
	@echo "  ML-Based Adaptive Cloud Resource Scheduling (Phase 3)"
	@echo "  ====================================================="
	@echo ""
	@echo "  make install       Python venv + pinned requirements + frontend packages"
	@echo "  make install-gpu   Swap in CUDA PyTorch (NVIDIA GPU; CNN-BiLSTM trains several times faster)"
	@echo "  make data          Training trace, 100 training-pool VMs, 30 evaluation VMs (downloads ~134 MB once)"
	@echo "  make train         Train all models on the 101-VM pool (early stopping on validation)"
	@echo "  make experiments   Multi-VM test-period study -> outputs/experiments/ (JOBS=$(JOBS))"
	@echo "  make ablation      CNN-BiLSTM ablation study -> outputs/experiments/ablation.json"
	@echo "  make paper         Efficiency benchmark + LaTeX tables and PDF figures -> outputs/paper/"
	@echo "  make reproduce     data + train + experiments + ablation + paper, in order"
	@echo "  make migrate       Apply Django migrations"
	@echo "  make backend       Django API on :8000"
	@echo "  make frontend      React dashboard on :5173"
	@echo "  make dev           Backend and frontend together"
	@echo "  make docker-up     Build and run with Docker (SKIP_TRAINING=0 to retrain)"
	@echo "  make test          ML, backend and frontend tests"
	@echo "  make test-api      Smoke-test the running API"
	@echo "  make clean         Remove caches and build output"
	@echo ""

install:
	python3 -m venv .venv
	$(VENV) pip install --upgrade pip
	$(VENV) pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cpu
	$(VENV) pip install -r requirements.txt
	$(NODE) cd frontend && npm install

install-gpu:
	$(VENV) pip install "torch==2.11.0+cu128" --index-url https://download.pytorch.org/whl/cu128

data:
	$(VENV) python data/bitbrains_loader.py --vms 30 --train-vms 100

train:
	$(VENV) MPLBACKEND=Agg TRAIN_JOBS=$(JOBS) python model/train_all.py

experiments:
	$(VENV) MPLBACKEND=Agg python scripts/run_experiments.py --jobs $(JOBS)

ablation:
	$(VENV) MPLBACKEND=Agg python scripts/run_ablation.py --jobs 5

paper:
	$(VENV) MPLBACKEND=Agg python scripts/benchmark_models.py
	$(VENV) MPLBACKEND=Agg python scripts/export_paper.py

reproduce: data train experiments ablation paper

migrate:
	$(VENV) cd backend && python manage.py migrate

backend:
	$(VENV) cd backend && python manage.py runserver 8000

frontend:
	$(NODE) cd frontend && npm run dev

dev:
	@echo "Starting backend on :8000 and frontend on :5173 ..."
	$(VENV) cd backend && python manage.py runserver 8000 &
	$(NODE) cd frontend && npm run dev

docker-up:
	docker compose up --build

docker-down:
	docker compose down

test: test-ml test-backend test-frontend
	@echo "All test suites passed"

test-ml:
	$(VENV) MPLBACKEND=Agg python -m unittest discover tests/test_model

test-backend:
	$(VENV) cd backend && MPLBACKEND=Agg python manage.py test

test-frontend:
	$(NODE) cd frontend && npm test

test-api:
	@curl -sf http://localhost:8000/api/ml/status/ > /dev/null && echo "✓ ml/status"
	@curl -sf http://localhost:8000/api/simulation/dataset-info/ > /dev/null && echo "✓ simulation/dataset-info"
	@curl -sf http://localhost:8000/api/ml/experiment-results/ > /dev/null && echo "✓ ml/experiment-results"
	@curl -sf -X POST http://localhost:8000/api/scheduler/compare/ \
	  -H "Content-Type: application/json" -d '{"steps":100,"seed":0,"include_oracle":true}' > /dev/null \
	  && echo "✓ scheduler/compare"
	@curl -sf -X POST http://localhost:8000/api/ml/compare-models/ \
	  -H "Content-Type: application/json" -d '{"steps":100,"seed":0}' > /dev/null && echo "✓ ml/compare-models"
	@curl -sf -X POST http://localhost:8000/api/ml/predict/ \
	  -H "Content-Type: application/json" -d '{"model_type":"gbr","history":[10,20,30,40,50,60,70,80,90,100]}' > /dev/null \
	  && echo "✓ ml/predict"
	@curl -sf http://localhost:8000/api/metrics/summary/ > /dev/null && echo "✓ metrics/summary"
	@curl -sf http://localhost:8000/api/anomaly/summary/ > /dev/null && echo "✓ anomaly/summary"
	@echo "All API checks passed"

clean:
	find . -type d -name __pycache__ -not -path "./.venv/*" -exec rm -rf {} + 2>/dev/null || true
	rm -rf .pytest_cache frontend/dist frontend/.vite
	@echo "Cleaned."
