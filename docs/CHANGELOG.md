# Changelog

## What-if Simulator

* **New page `/what-if`:** run on a **real Bitbrains VM** (held-out test period of VM 193 or the 30 unseen VMs; default VM 890), or give the models a workload for all four resources (scenario presets with base/peak levels, noise and seed, or typed values). The CNN-BiLSTM (or any model) forecasts it live; reactive, predictive and oracle schedulers run on the same simulator as the experiments. Shows unmet demand per resource, capacity cost and four demand/forecast/capacity charts.
* **New endpoints** `POST /api/scheduler/what-if/` (not stored) and `GET /api/scheduler/real-slice/`; the result includes the model's 5-minute forecast error next to persistence. Tests added (218 in total).
* **Scheduler Lab:** the chart now shows CPU, memory, network and disk (the compare endpoint returns the slice's raw demand), instead of CPU only.

## Documentation pass (after Phase 3)

* **Setup:** clone step, what to open after `make dev`, working no-`make` commands, troubleshooting table; README quick start links to it.
* **Accuracy fixes:** health endpoint lives in `ml_model` (not `jobs`); architecture diagram and layout include the jobs app, paper export and `outputs/paper/`; `model/README.md` describes the ensemble correctly (CNN-BiLSTM + GBR, online weights) and lists NLinear and `repro.py`; role badges are "experimental" for the ensemble; reproduce times and steps updated; NLinear cited as AAAI 2023; ensemble `p` = 16 noted.
* **Code:** `prepare_training_pool()` defaults to `config.TRAIN_POOL_SIZE` (100) instead of 20.

## Phase 3 Round 2 — bigger training pool

* **Training pool 50 → 100 VMs** (101 with VM 193; `TRAIN_POOL_SIZE = 100`, `make data` uses `--train-vms 100`).
* **GPU hyperparameter search** (`archive/round2-pipeline/tune/tune_gpu.py`, results in `gpu_results.json`) over hidden size, dropout, learning rate and batch size on validation MAE: the default configuration was best.
* **Adopted on validation only:** CNN-BiLSTM validation MAE 2.249 → 2.192. Test results afterwards: MAE 3.87 → 3.78, skill 18.0% → 20.3%, P90 coverage 90.2%. Round 1 models and results are in `archive/results-round1/`.
* **Fix:** the anomaly detector saved to a hard-coded `models/` path instead of `MODEL_DIR`, so the Round 2 swap deleted it and the anomaly-headroom ablation was skipped. It now uses `config.MODEL_DIR` (regression test added); the detector was refitted (identical: 175/3,500 training anomalies) and the experiments re-run.
* **Repository:** MIT licence, GitHub Actions workflow (research-core and backend tests, frontend lint/tests/build), Round 1/2 pipeline record in `archive/round2-pipeline/`, unused `install_nvm.sh` archived.
* **Docs and dashboard** updated to the new numbers; the CNN-BiLSTM architecture diagram now shows the real input length (45 steps) and features (no `log1p` when RevIN is on); scheduler model labelled "proposed" instead of "selected on validation".


## Phase 3 final — stronger CNN-BiLSTM and baselines

* **Training pool 20 → 50 VMs** (same seed, so the first 20 are unchanged).
* **Seed ensemble:** the CNN-BiLSTM is the average of 3 networks trained with different seeds.
* **Tuning on validation only:** hidden size and learning rate checked on the 31 VMs' validation segments; a setting is adopted only if it lowers validation MAE by more than 1% (`models/lstm_tuning.json`).
* **NLinear baseline** (`model/linear_model.py`): a linear model on normalised input, the comparison reviewers expect for a deep forecaster.
* **Ablation** compares single-seed variants like for like, plus a row for the 3-seed ensemble.
* **Explain a forecast:** attention weights from the CNN-BiLSTM (`/api/ml/explain/`, CNN-BiLSTM page).
* **Dashboard:** Report page (printable), per-resource accuracy, validation re-run inside Results, simplified Dataset page, Logs grouped last.
* **Backend:** training and multi-VM validation run as background jobs (`/api/jobs/`, 202 + polling, 409 when busy); `/api/health/`; request validation with serializers on compare/validation/explain; experiment results cached by file time; logging config; CORS origins from env.
* **Paper tooling:** reproducibility record (versions, hardware, git commit, data fingerprints, seeds) in every summary; `scripts/benchmark_models.py` (size, train time, latency, throughput); `scripts/export_paper.py` (LaTeX tables + PDF figures → `outputs/paper/`); `make paper`.
* **Docs:** new `PHASE_3_REVIEW.md` and `PHASE_4_PLAN.md` (short plan); the earlier detailed plan is `PHASE_4_REFERENCE.md`.

## Phase 3 — CNN-BiLSTM upgrade and adaptive ensemble

### Why

Per-VM analysis showed the CNN-BiLSTM was accurate on busy VMs like its
training VM (+16.6% vs persistence, 15/16 VMs) but failed on quiet VMs
(−49% median). It had learned VM 193's load level rather than load dynamics.

### Model

* **Per-window normalisation (RevIN)** in the CNN-BiLSTM: each input window is
  standardised by its own mean and spread, and forecasts are de-normalised.
* **Quantile head:** P50 and P90 outputs, trained with pinball loss. P90 ≥ P50
  by construction. Exposed via `predict_batch_quantiles` / `predict_interval`.
* **Multi-VM training pool:** 50 extra VMs, disjoint from the 30 evaluation
  VMs (`data/bitbrains_loader.py --train-vms 50`). The CNN-BiLSTM and GBR are
  trained on VM 193 + the pool; early stopping uses the pool's validation
  segments.
* Training curve (train/validation loss per epoch) saved in `lstm_meta.json`.
* Ablation switches (`revin`, `use_cnn`, `use_attention`, `use_features`) and
  `scripts/run_ablation.py` → `outputs/experiments/ablation.json`.
* **Combined is now an adaptive ensemble** of the CNN-BiLSTM and GBR. Weights
  are set per resource and horizon from each component's errors over its last
  ~19 already-observed forecasts, with validation-based prior weights. It
  replaces the LSTM + ARIMA inverse-RMSE average, which could only pull the
  LSTM down.
* `ML_MODEL_DIR` (staging folder) and `REUSE_TRAINED` options for training.

### Dashboard and API

* New **CNN-BiLSTM** page: architecture diagram, training curve, ablation table
  and chart.
* Role badges everywhere: proposed / baseline / naive / ensemble.
* Results page: accuracy vs workload level per VM; P90 coverage.
* Model Comparison: CNN-BiLSTM P90 band.
* API: `experiment-results` returns `ablation`, `per_vm` and `interval`;
  `compare-models` chart returns `lstm_p90`.
* API training of `combined` uses the multi-VM pool; the model-type labels
  were updated (migration).

### Presentation views

* **Report** page: one printable summary (Print / Save as PDF), data-driven.
* **Explain a forecast** on the CNN-BiLSTM page, via `POST /api/ml/explain/`:
  attention weights over the input window next to the P50/P90 forecast.
* **Per-resource accuracy** (table + bars) on Results and Report.
* Multi-VM validation is now a card on the Results page; the separate page is
  archived.
* Sidebar regrouped; the debugging views (Metrics, Run Logs, Anomaly Log) sit
  last under a muted "Logs" section.
* Dataset page simplified to split tiles, a trace browser and the two VM lists
  (`dataset-info` now returns `training_vms`). The "save slice", live-mode and
  run-history UI is archived (the API endpoints remain).

### Cleanup

* Removed the unused `MetricRecord` model and serializer (migration; code in
  `archive/backend/metrics/`).
* Removed unused frontend code (`WorkloadComparisonChart` wrapper,
  `RESOURCE_CONFIG`) and dead CSS (KPI cards, alerts, compare bars, research
  card).
* Dataset page no longer shows options for the removed synthetic patterns.

## Phase 3 — leak-free evaluation and multi-VM study

### Why

The Phase 2/early Phase 3 numbers were inflated by data leakage and were not
comparable between models. Every change below exists so that the reported
results survive scrutiny.

### Evaluation

* **One chronological split for everything** (`model/data_split.py`):
  70% train / 10% validation / 20% test.
  * Previously GBR shuffled overlapping windows, and schedulers were simulated
    on training data.
* **One evaluation module** (`model/forecast_eval.py`): every model is scored on
  the same windows and the same 5-step horizon.
  * Previously each model had its own test slice, and ARIMA used one step.
* **Per-resource metrics with macro averages**, plus skill vs persistence. The
  pooled R² that hid per-resource R² of −55 is gone.
* **Baselines** (persistence, moving average) are first-class models in the
  API and UI.
* **Multi-VM study** (`model/experiments.py`, `scripts/run_experiments.py`):
  * 31 VMs, each one independent sample
  * bootstrap CIs, paired Wilcoxon tests with Holm correction
* **Statistical validation** now uses independent VMs instead of 20 windows
  that overlapped by about 97%.

### Models

* GBR and LSTM predict the change from the last value (chosen on validation).
* LSTM: scalers fitted on train, early stopping on **validation** loss.
  * It now always receives enough history; before, inference passed 20 rows to
    a model that needs 45 and padded the rest.
* ARIMA: order and parameters fitted once on train; forecasts use the fixed
  parameters (Kalman filter) instead of refitting on 20 points.
* Combined: weights from validation RMSE on shared windows (superseded by the
  adaptive ensemble above).
* Scheduling model chosen by mean validation MAE across VMs (now GBR).

### Schedulers

* Reactive, predictive and oracle share one sizing rule, scale-down
  stabilisation and start-up delay (`model/scheduler_base.py`,
  `model/simulation.py`). Only the planned demand differs.
  * Previously reactive moved one unit at a time, so it was a weak baseline.
* **Units fixed:** the predictive scheduler now forecasts raw demand. Before, it
  fed models utilisation relative to current capacity, a different quantity from
  what they were trained on.
* Added the oracle (upper bound), adaptive margin (online conformal-style),
  reactive + margin baseline, and 5/15-minute start-up delays.
* Removed the ad-hoc "spike fast path", which bypassed the model and made the
  result hard to attribute.
* Fixed a bug where network/disk thresholds were always lowered, not only on
  anomalies.
* Unmet demand (demand > capacity) is now the headline service metric.

### Data

* `load()` is read-only; it used to rewrite the processed files on every call.
* Network/disk normalised by the p99 of the training part only.
* 30 evaluation VMs prepared from the archive with a fixed seed and documented
  criteria.

### Backend and frontend

* New endpoints: `/ml/experiment-results/` (+ figures),
  `/simulation/dataset-info/`.
* New scheduler options: `target_util`, `model_type`, `use_margin`,
  `include_oracle`.
* New fields and migrations: unmet demand, settings, full comparison metrics.
* New pages: Methodology and Results. Rewritten: Overview, Model Comparison,
  Scheduler Lab, Multi-VM Validation, Training. Fixed: Metrics, Logs, Dataset,
  Anomaly.
* Fixed frontend bugs:
  * forecast chart received the wrong props and never rendered
  * radar chart had a made-up "Fit Quality" axis
  * Metrics showed R² under an "Accuracy" label
  * hard-coded "Backend Online"
  * missing favicon
  * undefined CSS variables
* Removed: unused pages, charts, assets, `lucide-react`, synthetic-pattern
  leftovers. All moved to `archive/`.

### Tooling

* One pinned `requirements.txt` (`seaborn` was unused).
* Makefile targets `data`, `train`, `experiments`, `reproduce`, `test-*`.
* Docker uses the shipped models by default (`SKIP_TRAINING=0` to retrain).
* Test suites: research core 81, backend 51, frontend 25.

## 2026-05-14 — Accuracy metric and UI fixes

* Persisted `*_accuracy` for model comparisons; accuracy shown across pages.
* (Accuracy is now defined as the share of forecasts within ±5 percentage
  points, shown as "hit rate".)
