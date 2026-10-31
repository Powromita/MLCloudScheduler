#!/usr/bin/env bash
set -euo pipefail
cd <repo>
PY=.venv/bin/python
exec >>models_staging/finish_round1.log 2>&1
echo "== $(date) ablation"
MPLBACKEND=Agg $PY -u scripts/run_ablation.py --jobs 3 --threads 2
echo "== $(date) benchmark + paper export"
MPLBACKEND=Agg $PY -u scripts/benchmark_models.py
MPLBACKEND=Agg $PY -u scripts/export_paper.py
echo "== $(date) DONE"
