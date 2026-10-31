"""
model/inference.py
-------------------
Unified multi-resource prediction interface for all four models:
LSTM, ARIMA, Combined ensemble, and GBR.

All models accept a window of shape (20, 4) and return per-resource
5-step forecasts via a single predict() entry point.
"""

import os
import json
import numpy as np

MODEL_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")

WINDOW_SIZE      = 20
FORECAST_HORIZON = 5
N_FEATURES       = 4

_MODEL_ARTIFACTS = {
    "gbr":      ("gbr_model.pkl", "scaler.pkl"),
    "lstm":     ("lstm_model.pt",),
    "arima":    ("arima_meta.json",),
    "combined": ("combined_meta.json",),
}

# Per-model singletons cache
_models: dict = {}


def _load_gbr():
    import joblib
    mp = os.path.join(MODEL_DIR, "gbr_model.pkl")
    sp = os.path.join(MODEL_DIR, "scaler.pkl")
    if not (os.path.exists(mp) and os.path.exists(sp)):
        raise FileNotFoundError("GBR model not found. Run model/train_gbr.py")
    obj = {"model": joblib.load(mp), "scaler": joblib.load(sp)}
    meta_path = os.path.join(MODEL_DIR, "gbr_meta.json")
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            obj["meta"] = json.load(f)
    return obj


def _load_lstm():
    from model.lstm_model import LSTMForecaster
    m = LSTMForecaster()
    if not m.load(MODEL_DIR):
        raise FileNotFoundError("LSTM model not found. Run model/train_all.py")
    return m


def _load_arima():
    from model.arima_model import ARIMAForecaster
    m = ARIMAForecaster()
    if not m.load(MODEL_DIR):
        raise FileNotFoundError("ARIMA model not found. Run model/train_all.py")
    return m


def _load_combined():
    from model.combined_model import CombinedForecaster
    m = CombinedForecaster()
    if not m.load(MODEL_DIR):
        raise FileNotFoundError("Combined model not found. Run model/train_all.py")
    return m


_LOADERS = {
    "gbr":      _load_gbr,
    "lstm":     _load_lstm,
    "arima":    _load_arima,
    "combined": _load_combined,
}


def _get_model(model_type: str):
    if model_type not in _LOADERS:
        raise ValueError(
            f"Unknown model_type '{model_type}'. Supported: {', '.join(_LOADERS.keys())}"
        )
    if model_type not in _models:
        _models[model_type] = _LOADERS[model_type]()
    return _models[model_type]


def _normalize_window(window) -> np.ndarray:
    """Normalize input array to shape (WINDOW_SIZE, N_FEATURES)."""
    if isinstance(window, list):
        window = np.array(window, dtype=np.float32)
    if window.ndim == 1:
        w = window[-WINDOW_SIZE:]
        window = np.column_stack([w, w * 0.7, w * 0.5, w * 0.4])
    return window[-WINDOW_SIZE:]


def predict(model_type: str, window: np.ndarray) -> dict:
    """
    Unified prediction interface for all models.

    Returns dict:
      {"cpu": [f1..f5], "memory": [f1..f5], "network": [f1..f5], "disk": [f1..f5]}
    """
    norm_window = _normalize_window(window)
    model = _get_model(model_type)

    if model_type == "gbr":
        scaler = model["scaler"]
        gbr_model = model["model"]
        window_scaled = scaler.transform(norm_window)
        X = window_scaled.flatten().reshape(1, -1)
        pred_flat = gbr_model.predict(X)[0]
        pred = pred_flat.reshape(FORECAST_HORIZON, N_FEATURES)
        pred_inv = scaler.inverse_transform(pred)
    elif model_type == "arima":
        pred_inv = model.predict(norm_window, steps=FORECAST_HORIZON)
    else:  # lstm, combined
        pred_inv = model.predict(norm_window)

    pred_inv = np.clip(pred_inv, 0, 100)
    return {
        "cpu":     [round(float(v), 4) for v in pred_inv[:, 0]],
        "memory":  [round(float(v), 4) for v in pred_inv[:, 1]],
        "network": [round(float(v), 4) for v in pred_inv[:, 2]],
        "disk":    [round(float(v), 4) for v in pred_inv[:, 3]],
    }


def predict_all(window: np.ndarray) -> dict:
    """Run all available models and return dict of per-model predictions."""
    results = {}
    for mt in _LOADERS.keys():
        try:
            results[mt] = predict(model_type=mt, window=window)
        except Exception:
            results[mt] = None
    return results


def model_is_ready(model_type: str = "gbr") -> bool:
    artifacts = _MODEL_ARTIFACTS.get(model_type)
    if not artifacts:
        return False
    return all(os.path.exists(os.path.join(MODEL_DIR, f)) for f in artifacts)


def all_model_statuses() -> dict:
    return {mt: model_is_ready(mt) for mt in _LOADERS.keys()}


def invalidate_cache(model_type: str | None = None):
    """Clear singleton cache after retraining."""
    global _models
    if model_type:
        _models.pop(model_type, None)
    else:
        _models.clear()
