#!/usr/bin/env bash
# Round 2: 100-VM training pool + GPU tuning (validation only) → retrain all → experiments → ablation → paper.
set -euo pipefail
cd <repo>
PY=.venv/bin/python
exec >>models_staging/pipeline3.log 2>&1
echo "== $(date) archiving round 1"
mkdir -p archive/results-round1
cp -r outputs/experiments archive/results-round1/ 2>/dev/null || true
cp -r outputs/paper archive/results-round1/ 2>/dev/null || true
cp -r models archive/results-round1/models 2>/dev/null || true

echo "== $(date) training pool → 100 VMs"
$PY -c "import sys; sys.path.insert(0,'.'); from data.bitbrains_loader import prepare_training_pool; print(len(prepare_training_pool(100)))"
sed -i 's/TRAIN_POOL_SIZE = 50/TRAIN_POOL_SIZE = 100/' model/config.py
sed -i 's/--train-vms 50/--train-vms 100/' Makefile

echo "== $(date) GPU tuning"
$PY -u models_staging/tune/tune_gpu.py
$PY - <<'PYEOF'
import json, re
res = json.load(open('models_staging/tune/gpu_results.json'))
base = next(r for r in res if r['name'] == 'base')
best = min(res, key=lambda r: r['val_mae'])
choice = {'chosen': 'base', 'base_val_mae': base['val_mae'], 'candidates': res,
          'rule': 'adopt the best configuration only if its mean validation MAE (31 VMs) is >1% below the default'}
if best['name'] != 'base' and best['val_mae'] < base['val_mae'] * 0.99:
    p = 'model/lstm_model.py'; s = open(p).read()
    for k, v in best['config'].items():
        s = re.sub(rf'^{k}\s*=.*$', f'{k} = {v}', s, count=1, flags=re.M)
    open(p, 'w').write(s)
    choice['chosen'] = best['name']
choice['chosen_val_mae'] = best['val_mae'] if choice['chosen'] != 'base' else base['val_mae']
json.dump(choice, open('models_staging/tune/choice.json', 'w'), indent=1)
print('CHOSEN', choice['chosen'])
PYEOF

echo "== $(date) training all models (101-VM pool)"
rm -f models_staging/*.pkl models_staging/*.pt models_staging/*.json
ML_MODEL_DIR=$PWD/models_staging MPLBACKEND=Agg TRAIN_JOBS=6 $PY -u model/train_all.py
cp models_staging/tune/choice.json models_staging/lstm_tuning.json

echo "== $(date) validation check: keep round 2 only if the CNN-BiLSTM improves on validation"
$PY - <<'PYEOF'
import json, sys
r1 = json.load(open('archive/results-round1/models/training_summary.json'))['meta']['selection_val_mae']['lstm']
r2 = json.load(open('models_staging/training_summary.json'))['meta']['selection_val_mae']['lstm']
print(f'CNN-BiLSTM mean validation MAE (31 VMs): round 1 {r1:.4f}  round 2 {r2:.4f}')
json.dump({'round1_val_mae': r1, 'round2_val_mae': r2, 'kept': 'round2' if r2 < r1 else 'round1'},
          open('models_staging/round_decision.json', 'w'), indent=1)
if r2 >= r1:
    print('KEEP ROUND 1 — round 2 did not improve validation MAE'); sys.exit(3)
print('ADOPT ROUND 2')
PYEOF

echo "== $(date) swapping models"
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
