# Scripts

Operational entry points currently live in the `model/` package because they
share the ML implementation modules. Run them from the repository root:

```bash
python model/train_all.py
python model/evaluate.py
python data/bitbrains_loader.py
python scripts/evaluate_phase3.py
```

The `datasets/` directory contains raw and processed inputs, while `models/`
contains trained artifacts.

## Phase 3 evaluator

`evaluate_phase3.py` compares persistence, moving-average, GBR, LSTM, ARIMA,
and Combined forecasts. It reports MAE, RMSE, R², and P95 absolute error
separately for CPU, memory, network, and disk across forecast horizons 1–5.
It uses a chronological holdout and writes results to `outputs/phase3/`.

See [`docs/PHASE_3_EVALUATION.md`](../docs/PHASE_3_EVALUATION.md) for the
evaluation protocol and interpretation guidance.
