"""
model/inference.py
-------------------
One prediction interface for every forecaster (baselines included).

    predict(model_type, history)        -> {"cpu": [5], "memory": [5], ...}
    predict_array(model_type, history)  -> np.ndarray (5, 4)
    predict_batch(model_type, data, origins) -> np.ndarray (n, 5, 4)

``history`` is the most recent observations, shape (n, 4), oldest first.
Pass at least CONTEXT_SIZE (64) rows for full accuracy; shorter histories
are padded by repeating the first row.
"""

from __future__ import annotations

import os

import numpy as np

from model.config import (ALL_MODELS, BASELINE_MODELS, CONTEXT_SIZE, FORECAST_HORIZON,
                          MODEL_DIR, N_FEATURES, RESOURCE_NAMES)

WINDOW_SIZE = CONTEXT_SIZE  # kept for older imports

_MODEL_ARTIFACTS = {
    "gbr": ("gbr_model.pkl",),
    "nlinear": ("nlinear_model.pkl",),
    "lstm": ("lstm_model.pt", "lstm_scaler.pkl", "lstm_target_scaler.pkl"),
    "arima": ("arima_meta.json",),
    "combined": ("combined_meta.json", "lstm_model.pt", "gbr_model.pkl"),
}

_models: dict = {}


def _load(model_type: str):
    if model_type == "persistence":
        from model.baselines import PersistenceForecaster
        return PersistenceForecaster()
    if model_type == "moving_average":
        from model.baselines import MovingAverageForecaster
        return MovingAverageForecaster()
    if model_type == "gbr":
        from model.gbr_model import GBRForecaster
        m = GBRForecaster()
    elif model_type == "nlinear":
        from model.linear_model import NLinearForecaster
        m = NLinearForecaster()
    elif model_type == "lstm":
        from model.lstm_model import LSTMForecaster
        m = LSTMForecaster()
    elif model_type == "arima":
        from model.arima_model import ARIMAForecaster
        m = ARIMAForecaster()
    elif model_type == "combined":
        from model.combined_model import CombinedForecaster
        m = CombinedForecaster()
    else:
        raise ValueError(f"Unknown model_type '{model_type}'. Supported: {', '.join(ALL_MODELS)}")
    if not m.load(MODEL_DIR):
        raise FileNotFoundError(f"{model_type} model not found. Run `make train`.")
    return m


def get_model(model_type: str):
    if model_type not in _models:
        _models[model_type] = _load(model_type)
    return _models[model_type]


def _as_history(history) -> np.ndarray:
    arr = np.asarray(history, dtype=float)
    if arr.ndim == 1:
        # A single CPU series: other channels are unknown, so hold them at 0.
        arr = np.column_stack([arr] + [np.zeros_like(arr)] * (N_FEATURES - 1))
    return arr[-CONTEXT_SIZE:]


def predict_array(model_type: str, history) -> np.ndarray:
    pred = get_model(model_type).predict(_as_history(history))
    return np.clip(np.asarray(pred, dtype=float), 0, 100)


def predict(model_type: str, window) -> dict:
    """Return per-resource 5-step forecasts as plain lists."""
    pred = predict_array(model_type, window)
    return {name: [round(float(v), 4) for v in pred[:, i]] for i, name in enumerate(RESOURCE_NAMES)}


def predict_batch(model_type: str, data: np.ndarray, origins) -> np.ndarray:
    return np.clip(get_model(model_type).predict_batch(np.asarray(data, dtype=float), origins), 0, 100)


def predict_batch_quantiles(model_type: str, data: np.ndarray, origins) -> dict | None:
    """{"p50": (n,5,4), "p90": (n,5,4)} for models with a quantile head, else None."""
    model = get_model(model_type)
    if not hasattr(model, "predict_batch_quantiles"):
        return None
    out = model.predict_batch_quantiles(np.asarray(data, dtype=float), origins)
    return {k: np.clip(v, 0, 100) for k, v in out.items()} if len(out) > 1 else None


def predict_interval(model_type: str, history) -> dict | None:
    """{"p50": {resource: [5]}, "p90": {...}} for models with a quantile head, else None."""
    model = get_model(model_type)
    if not hasattr(model, "predict_quantiles"):
        return None
    out = model.predict_quantiles(_as_history(history))
    if len(out) < 2:
        return None
    return {k: {name: [round(float(x), 4) for x in np.clip(v[:, i], 0, 100)]
                for i, name in enumerate(RESOURCE_NAMES)} for k, v in out.items()}


def explain_lstm(history) -> dict | None:
    """Attention weights and P50/P90 forecast for the CNN-BiLSTM (None if unavailable)."""
    model = get_model("lstm")
    if not hasattr(model, "explain"):
        return None
    return model.explain(_as_history(history))


def predict_all(window) -> dict:
    results = {}
    for mt in ALL_MODELS:
        try:
            results[mt] = predict(mt, window)
        except Exception:
            results[mt] = None
    return results


def model_is_ready(model_type: str = "gbr") -> bool:
    if model_type in BASELINE_MODELS:
        return True
    artifacts = _MODEL_ARTIFACTS.get(model_type)
    if not artifacts:
        return False
    if not all(os.path.exists(os.path.join(MODEL_DIR, f)) for f in artifacts):
        return False
    # Files can exist but be unusable (e.g. an artifact from an older format),
    # so "ready" means the model actually loads. Loaded models are cached.
    try:
        get_model(model_type)
        return True
    except Exception:
        return False


def all_model_statuses() -> dict:
    return {mt: model_is_ready(mt) for mt in ALL_MODELS}


def invalidate_cache(model_type: str | None = None):
    """Clear cached models after retraining."""
    if model_type:
        _models.pop(model_type, None)
        if model_type in ("lstm", "gbr"):
            _models.pop("combined", None)
    else:
        _models.clear()


__all__ = ["predict", "predict_array", "predict_batch", "predict_batch_quantiles",
           "predict_interval", "explain_lstm", "predict_all", "model_is_ready",
           "all_model_statuses", "invalidate_cache", "FORECAST_HORIZON", "N_FEATURES",
           "WINDOW_SIZE"]
