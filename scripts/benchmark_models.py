"""Model size and inference cost for every forecaster (for the paper's efficiency table).

Measures, on this machine:
  * size: trainable parameters (CNN-BiLSTM, NLinear, ARIMA) or trees (GBR)
  * latency: median milliseconds for ONE 5-step forecast from a 64-step history
  * throughput: forecasts per second when forecasting 1,000 origins in a batch
  * training time, where the training run recorded it

Usage:
    python scripts/benchmark_models.py

Writes outputs/experiments/efficiency.json.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from model.config import ALL_MODELS, EXPERIMENT_DIR, MODEL_DIR  # noqa: E402


def size_of(model_type: str, model) -> dict:
    if model_type == "lstm":
        members = getattr(model, "_members", None) or [model._model]
        per = sum(p.numel() for p in members[0].parameters())
        return {"parameters": int(per * len(members)), "parameters_per_network": int(per),
                "networks": len(members)}
    if model_type == "gbr":
        trees = sum(len(est.estimators_) for est in model._model.estimators_)
        return {"trees": int(trees), "outputs": len(model._model.estimators_)}
    if model_type == "nlinear":
        return {"parameters": int(model._coef.size + model._intercept.size)}
    if model_type == "arima":
        return {"parameters": int(sum(len(p or []) for p in model._params))}
    if model_type == "combined":
        return {"note": "CNN-BiLSTM + GBR + per-resource weights"}
    return {"parameters": 0}


def main():
    from data.bitbrains_loader import load
    from model.data_split import split_bounds
    from model.inference import get_model

    with open(os.path.join(MODEL_DIR, "training_summary.json")) as fh:
        summary = json.load(fh)
    data = load()
    start, end = split_bounds(len(data))["test"]
    origins = np.arange(start, start + 1000)
    rows = {}
    for mt in ALL_MODELS:
        model = get_model(mt)
        history = data[start - 64:start]
        model.predict(history)                                # warm-up
        times = []
        for _ in range(30 if mt != "arima" else 10):
            t = time.perf_counter()
            model.predict(history)
            times.append((time.perf_counter() - t) * 1000)
        n = 1000 if mt not in ("arima", "combined") else 200
        t = time.perf_counter()
        model.predict_batch(data, origins[:n])
        batch_s = time.perf_counter() - t
        training = summary.get(mt, {}).get("training", {}) if isinstance(summary.get(mt), dict) else {}
        rows[mt] = {
            **size_of(mt, model),
            "latency_ms_median": round(float(np.median(times)), 3),
            "throughput_per_s": round(n / batch_s, 1),
            "training_seconds": training.get("seconds"),
        }
        print(f"  {mt:15s} {rows[mt]}")
    out = {"cpu_cores": os.cpu_count(), "models": rows,
           "note": "Single-process CPU timings on the machine named in summary.json reproducibility."}
    Path(EXPERIMENT_DIR).mkdir(parents=True, exist_ok=True)
    with open(os.path.join(EXPERIMENT_DIR, "efficiency.json"), "w") as fh:
        json.dump(out, fh, indent=2)
    print(f"Wrote {EXPERIMENT_DIR}/efficiency.json")


if __name__ == "__main__":
    main()
