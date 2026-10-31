"""
model/training.py
-----------------
Shared helpers for the train_* scripts: load the primary trace, split it
chronologically, and score a trained model on the held-out test segment.
"""

from __future__ import annotations

import json
import os

import numpy as np

from model.config import FORECAST_MODELS, MODEL_DIR
from model.data_split import split_bounds


def load_primary() -> tuple[np.ndarray, dict]:
    from data.bitbrains_loader import load

    data = load()
    return data, split_bounds(len(data))


def train_val(data: np.ndarray, bounds: dict) -> tuple[np.ndarray, np.ndarray]:
    return data[slice(*bounds["train"])], data[slice(*bounds["val"])]


def training_pool(data: np.ndarray | None = None, bounds: dict | None = None):
    """Train and validation segments of the primary VM plus every extra training VM."""
    from data.bitbrains_loader import list_train_vms, load_train_vm
    from model.data_split import split_bounds

    if data is None:
        data, bounds = load_primary()
    series = [data] + [load_train_vm(v) for v in list_train_vms()]
    tr, va = [], []
    for s in series:
        b = bounds if s is data else split_bounds(len(s))
        tr.append(s[slice(*b["train"])])
        va.append(s[slice(*b["val"])])
    return tr, va


def score(model_type: str, data: np.ndarray, bounds: dict, segment: str = "test") -> dict:
    """Score a saved model on ``segment`` against the persistence baseline."""
    from model.forecast_eval import evaluate_segment
    from model.inference import invalidate_cache

    invalidate_cache(model_type)
    start, end = bounds[segment]
    metrics, _ = evaluate_segment(data, start, end, [model_type])
    return metrics[model_type]


def best_model(summary: dict) -> str | None:
    """Model with the lowest *validation* MAE (never chosen on test)."""
    candidates = {m: v.get("val", {}).get("mae") for m, v in summary.items()
                  if isinstance(v, dict) and m in FORECAST_MODELS}
    candidates = {m: v for m, v in candidates.items() if v is not None}
    return min(candidates, key=candidates.get) if candidates else None


def selected_model(default: str = "gbr") -> str:
    """Model the predictive scheduler should use (the proposed model, as recorded by train_all)."""
    path = os.path.join(MODEL_DIR, "training_summary.json")
    try:
        with open(path) as fh:
            return json.load(fh).get("meta", {}).get("selected_model") or default
    except (OSError, json.JSONDecodeError):
        return default


def print_metrics(name: str, m: dict):
    print(f"  {name.upper():14s} MAE={m['mae']:.3f}  RMSE={m['rmse']:.3f}  "
          f"CPU R²={m['cpu_r2']}  skill={m.get('skill')}")
