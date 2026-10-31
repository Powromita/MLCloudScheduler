# Round 1 / Round 2 training pipeline (Phase 3)

Record of how the final Phase 3 models were produced. Kept for reference; the
scripts use absolute paths from the machine they ran on.

| File | What it did |
|---|---|
| `pipeline.sh`, `finish_round1.sh`, `after_ablation.sh` (+ `.log`) | Round 1: train on the 51-VM pool, experiments, ablation, paper export. |
| `pipeline3.sh` (+ `pipeline3.log`) | Round 2: archive Round 1, enlarge the pool to 101 VMs, GPU tuning, retrain into a staging folder (`ML_MODEL_DIR`), adopt only if the CNN-BiLSTM's validation MAE improved, then experiments, ablation, benchmark and paper export. |
| `tune/tune_gpu.py`, `tune/gpu_results.json` | GPU hyperparameter search on validation MAE (hidden size, dropout, learning rate, batch size). The default configuration won. |
| `tune/tune.py`, `tune/log.txt`, `tune/choice.json` | Earlier CPU tuning attempt (stopped: too slow on CPU). |
| `lstm_tuning.json`, `round_decision.json` | Tuning summary and the adopt/keep decision (validation MAE 2.2491 → 2.1917: adopted). |

Note: during Round 2 the anomaly detector ignored `ML_MODEL_DIR` and was then
deleted by the swap step; it was refitted (identical result) and
`model/anomaly_detector.py` now uses the shared `MODEL_DIR`.
