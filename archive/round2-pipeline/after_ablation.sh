#!/usr/bin/env bash
set -euo pipefail
cd <repo>
PY=.venv/bin/python
exec >>models_staging/after_ablation.log 2>&1
until grep -q "== .* DONE" models_staging/finish_round1.log; do sleep 20; done
echo "== $(date) experiments (scheduler model = CNN-BiLSTM)"
MPLBACKEND=Agg $PY -u scripts/run_experiments.py --jobs 6
echo "== $(date) paper export"
MPLBACKEND=Agg $PY -u scripts/export_paper.py
echo "== $(date) DONE"
