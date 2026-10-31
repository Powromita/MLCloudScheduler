# Models

Every forecaster has the same interface:

```python
predict(history)              # (n, 4) oldest-first → (5, 4) forecast for t+1 … t+5
predict_batch(data, origins)  # forecasts at many origins; origin t reads only data[:t]
save(dir) / load(dir)
```

`model/inference.py` wraps them all (baselines included):

```python
from model.inference import predict, predict_array, predict_batch
predict("gbr", history)   # {"cpu": [...5], "memory": [...], "network": [...], "disk": [...]}
```

Shared constants are in `model/config.py`:

| Constant | Value |
|---|---|
| horizon | 5 steps (25 minutes) |
| history passed to every model | 64 steps |
| resources | cpu, memory, network, disk |
| split | 70 / 10 / 20 |

## NLinear (linear baseline) — `model/linear_model.py`

One linear layer per resource: the last 64 steps minus the last value → the
change over the next 5 steps (Zeng et al., "Are Transformers Effective for
Time Series Forecasting?", AAAI 2023). Fitted with ridge regression on the same
multi-VM pool. It answers whether the deep model beats a well-normalised
linear one.

## Baselines — `model/baselines.py`

| | Forecast |
|---|---|
| `persistence` | the last observed value, repeated |
| `moving_average` | the mean of the last 6 steps (30 min), repeated |

A learned model is only worth using if it beats these. **Skill** = 1 − MAE / MAE(persistence).

## GBR — `model/gbr_model.py`

* **Training data:** the same multi-VM pool as the CNN-BiLSTM (subsampled to
  40,000 windows), so the comparison is fair.
* **Features (92):**
  * last 20 steps × 4 resources, minus the last value, ÷ 100
  * the last value, window mean and window std per resource
* **Target (20):** the change from the last value at t+1 … t+5 for each
  resource. Forecast = last value + predicted change.
* **Model:** `MultiOutputRegressor(GradientBoostingRegressor(n_estimators=200,
  max_depth=3, learning_rate=0.05, subsample=0.8, loss="absolute_error"))`.
* The change target and the loss were chosen on the validation segment.
* **Artifacts:** `models/gbr_model.pkl`, `models/gbr_meta.json`.

## CNN-BiLSTM (proposed model) — `model/lstm_model.py`

```text
history (45 steps × 4)
  → per-window normalisation (RevIN): (x − window mean) / max(window std, 1 pp)
  → features per step: value, lags 1–5, rolling mean/std (5)  = 32 features × 40 steps
  → Conv1D(64, k=3) + MaxPool(2)
  → BiLSTM(64) → Dropout(0.2) → BiLSTM(32)
  → additive temporal attention
  → Dense(32) → P50 head and P90 head (5 steps × 4 resources each)
  → × window std, + last value
```

* **Per-window normalisation (RevIN).** The model sees the *shape* of recent
  load rather than its level. Without it, a model trained on a busy VM fails on
  quiet ones; see the ablation.
* **Target:** the change from the last value, so "no change" is the default.
* **Quantile head:** pinball loss for P50 and P90. P90 = P50 + softplus(·), so it
  is never below P50. `predict()` returns P50; `predict_batch_quantiles()`
  returns both.
* **Multi-VM training:** the training segments of VM 193 plus 100 extra VMs
  (`datasets/processed/train_vms/`, disjoint from the 30 evaluation VMs); about
  350,000 windows, of which 120,000 are sampled per network. Early stopping uses
  their validation segments.
* **Seed ensemble:** 3 networks trained with different seeds; their outputs
  (P50, P90, attention) are averaged. Lower variance, more stable results.
* **Explain:** `explain(history)` returns the attention weights over the input
  window plus the P50/P90 forecast (dashboard: CNN-BiLSTM page).
* **Optimiser:** Adam (lr 1e-3, halved on plateau), batch 256, up to 60 epochs,
  patience 8.
* **Ablation switches:** `revin`, `use_cnn`, `use_attention`, `use_features`;
  results via `scripts/run_ablation.py`.
* **Artifacts:** `lstm_model.pt`, `lstm_scaler.pkl`, `lstm_target_scaler.pkl`,
  `lstm_meta.json` (config + per-epoch train/val loss).

## ARIMA — `model/arima_model.py`

* One model per resource.
* **Order** (p∈0..3, d∈0..1, q∈0..2) chosen by AIC on the last 1,500 training
  steps; the parameters are then fitted.
* **Forecasting:** the parameters stay fixed. `ARIMA(history, order).filter(params)`
  runs the Kalman filter over the last 64 steps and forecasts 5 steps. Nothing
  is re-estimated on test data, and each forecast takes a few milliseconds.
* **Artifacts:** `arima_meta.json` (orders and parameters).

## Combined: adaptive ensemble — `model/combined_model.py`

Experimental (work in progress): a CNN-BiLSTM + GBR ensemble whose weights
follow recent accuracy.

* Weights are set per resource and per horizon:
  `w_lstm = 1 / (1 + (e_lstm / e_gbr)^p)`.
* `e_*` is each component's error over its last 19 forecasts whose actual values
  are **already observed**. Each component is backtested inside the given
  history, so the ensemble is stateless.
* With too few recent errors it falls back to prior weights (inverse validation
  MAE).
* `p` is chosen on validation data from {2, 4, 8, 16} (16 for the current models).
* **Why:** the two components are best on different VMs and at different times,
  so fixed weights lose. Following whichever was recently more accurate wins on
  validation.
* **Artifacts:** `combined_meta.json`.

## Anomaly detector — `model/anomaly_detector.py`

* Isolation Forest (contamination 5%) fitted on the training segment.
* Plus a rolling z-score (window 30, threshold 3).
* `check(obs)` returns both flags. `flags_batch(series)` is the vectorised version.
* It works on raw demand (0–100), the same scale it was trained on.

## Training — `model/train_all.py`

```bash
make train          # or: python model/train_all.py
```

1. Fit GBR and the CNN-BiLSTM on the multi-VM training pool. Fit ARIMA (a
   per-VM statistical baseline) and the anomaly detector on VM 193's training
   segment. Fit the Combined weights on the pool's validation segments.
   `REUSE_TRAINED=gbr,lstm` skips refitting saved models, and `ML_MODEL_DIR`
   writes to another folder.
2. Score every model, baselines included, on the validation and test segments
   with `model/forecast_eval.py`.
3. **Record the scheduling model.** The predictive scheduler uses the proposed
   CNN-BiLSTM by design (`selected_model`). The model with the lowest mean
   validation MAE across all prepared VMs is recorded as `best_on_validation`
   (currently the experimental ensemble), with every model's validation MAE in
   `selection_val_mae`.
4. Write `models/training_summary.json`:

   ```json
   { "meta": {"split": ..., "selected_model": "lstm", "best_on_validation": ..., "selection_val_mae": {...}},
     "<model>": { <test metrics>, "val": {...}, "training": {...} } }
   ```

Individual scripts (`train_gbr.py`, `train_lstm.py`, `train_arima.py`) train
and score one model each.

## Metrics — `model/forecast_eval.py`

See [methodology.md §6](methodology.md#6-metrics). `evaluate_segment(data,
start, end, models)` scores every model on forecasts whose targets fall in
`[start, end)`.
