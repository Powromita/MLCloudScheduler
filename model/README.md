# model/ — research core

Plain Python (no Django). Used by the training scripts, the experiments, the
backend and the tests.

| File | Purpose |
|---|---|
| `config.py` | Shared contract: resources, horizon (5), history (64), split (70/10/20), paths |
| `data_split.py` | Chronological train / validation / test boundaries |
| `workload_generator.py` | Trace slices; `test_slice_with_context()` for test-period runs |
| `baselines.py` | Naive baselines: persistence and moving average (30 min) |
| `linear_model.py` | NLinear baseline (ridge regression per resource on the last 64 steps) |
| `gbr_model.py` | GBR baseline: gradient boosting on lag features, change-from-last-value target, multi-VM training |
| `lstm_model.py` | **Proposed model**: CNN-BiLSTM with RevIN, attention and P50/P90 quantile heads (average of 3 networks; GPU if available) |
| `arima_model.py` | ARIMA baseline: per-resource order by AIC, fixed parameters, Kalman-filter forecasts |
| `combined_model.py` | Experimental adaptive ensemble: CNN-BiLSTM + GBR weighted online by their recent errors |
| `anomaly_detector.py` | Isolation Forest + rolling z-score |
| `inference.py` | One `predict` / `predict_batch` interface for every model |
| `forecast_eval.py` | The only place forecast metrics are computed |
| `training.py` | Helpers shared by the `train_*` scripts; reads the selected model |
| `train_all.py`, `train_gbr.py`, `train_lstm.py`, `train_arima.py` | Training entry points |
| `metrics_collector.py` | Per-step scheduling metrics (unmet demand, overload, cost) |
| `scheduler_base.py` | Shared sizing rule and scale-down stabilisation |
| `reactive_scheduler.py`, `predictive_scheduler.py`, `oracle_scheduler.py` | The three schedulers |
| `simulation.py` | Step-by-step simulator with start-up delay and warm-up |
| `experiments.py` | Multi-VM study and statistics |
| `evaluate.py` | Quick three-scheduler comparison on one test slice |
| `repro.py` | Reproducibility record (package versions, hardware, git commit, data fingerprints, seeds) |

See [docs/models.md](../docs/models.md) and [docs/scheduling.md](../docs/scheduling.md).
