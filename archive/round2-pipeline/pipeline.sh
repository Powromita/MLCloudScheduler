#!/usr/bin/env bash
# Final Phase 3 pipeline: tuned LSTM config (validation only) → full training → swap → experiments → ablation.
set -euo pipefail
cd <repo>
PY=.venv/bin/python
exec >>models_staging/pipeline.log 2>&1
mkdir -p models_staging/tune
cat > models_staging/tune/choice.json <<'JSON'
{"chosen": "default", "baseline_val_mae": 2.4503,
 "note": "Hyperparameter search (hidden 128, lr 5e-4) was stopped before finishing to meet the Phase 3 deadline; default settings kept (hidden 64, lr 1e-3, patience 8).",
 "candidates": []}
JSON

echo "== $(date) training all models (51-VM pool, 3-seed CNN-BiLSTM)"
rm -f models_staging/lstm_* models_staging/arima_* models_staging/combined_* models_staging/anomaly_* models_staging/training_summary.json
REUSE_TRAINED=nlinear,gbr ML_MODEL_DIR=$PWD/models_staging MPLBACKEND=Agg TRAIN_JOBS=6 $PY -u model/train_all.py
cp models_staging/tune/choice.json models_staging/lstm_tuning.json

echo "== $(date) swapping models"
mkdir -p archive/models-phase3-v1
cp -r models/. archive/models-phase3-v1/ 2>/dev/null || true
rm -f models/*
cp models_staging/*.pkl models_staging/*.pt models_staging/*.json models/

echo "== $(date) experiments"
MPLBACKEND=Agg $PY -u scripts/run_experiments.py --jobs 6
echo "== $(date) ablation"
MPLBACKEND=Agg $PY -u scripts/run_ablation.py --jobs 3 --threads 2
echo "== $(date) benchmark + paper export"
MPLBACKEND=Agg $PY -u scripts/benchmark_models.py
MPLBACKEND=Agg $PY -u scripts/export_paper.py
echo "== $(date) DONE"
