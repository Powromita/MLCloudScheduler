# Phase 3 Evaluation

The Phase 3 evaluation uses the Bitbrains GWA-T-12 trace and the current
four-resource forecasting contract:

```text
CPU usage · memory usage · network I/O · disk I/O
```

The evaluator is implemented in
[`scripts/evaluate_phase3.py`](../scripts/evaluate_phase3.py).

## Compared forecasts

The evaluator compares:

1. Persistence baseline.
2. Moving-average baseline.
3. Gradient Boosting Regressor (GBR).
4. Long Short-Term Memory model (LSTM).
5. AutoRegressive Integrated Moving Average model (ARIMA).
6. Combined LSTM + ARIMA ensemble.

The baseline models provide a reference for deciding whether the more complex
models add predictive value.

## Reported metrics

Metrics are calculated independently for each resource and each forecast
horizon:

- MAE.
- RMSE.
- R².
- P95 absolute error.

The five forecast horizons represent the five future steps produced by the
models. With the Bitbrains five-minute sampling interval, these correspond to
approximately 5, 10, 15, 20, and 25 minutes ahead.

## Running the evaluator

From the repository root:

```bash
source .venv/bin/activate
python scripts/evaluate_phase3.py
```

For a quicker smoke run:

```bash
python scripts/evaluate_phase3.py --stride 200
```

Results are written to:

```text
outputs/phase3/metrics_by_resource_horizon.csv
outputs/phase3/evaluation_metadata.json
```

The evaluator uses the final chronological portion of the trace as a holdout;
it does not shuffle time-series observations. The metadata records the split,
window size, horizon, resources, evaluation-window count, and any model
loading errors.

The current saved artifacts are evaluated as-is. For a final leakage-free
benchmark, retrain candidate artifacts using only the chronological training
partition before evaluating the untouched holdout.

## Interpreting the results

- Lower MAE and RMSE indicate smaller prediction errors.
- Lower P95 error indicates fewer large misses.
- Higher R² indicates that the model explains more variation.
- Compare every model with both baselines.
- Inspect performance separately for CPU, memory, network, and disk.
- Inspect whether error grows at horizons 4 and 5.

Forecast accuracy should be considered together with the scheduler evaluation
in [`model/evaluate.py`](../model/evaluate.py), which compares predictive and
reactive scheduling on the same Bitbrains workload.
