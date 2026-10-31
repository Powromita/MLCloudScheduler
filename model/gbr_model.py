"""
model/gbr_model.py
------------------
Multi-output Gradient Boosting forecaster (residual formulation).

Input features for a forecast made after observing step t-1:
  * the last 20 steps × 4 resources, expressed relative to the last value
  * the last value, the window mean and the window std per resource
Target: the *change* from the last value at t … t+4 (5 × 4 = 20 outputs).
Forecast = last value + predicted change.

Predicting the change instead of the level makes "no change" (persistence)
the starting point, so the trees only have to learn departures from it.
This formulation and the absolute-error loss were chosen on the validation
segment. Everything is fitted on the training segment only.
"""

from __future__ import annotations

import json
import os

import joblib
import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.multioutput import MultiOutputRegressor

from model.config import FORECAST_HORIZON, GBR_WINDOW, MODEL_DIR, N_FEATURES

SCALE = 100.0  # inputs are on 0–100; divide so features are on ~0–1


def build_dataset(data: np.ndarray, window: int = GBR_WINDOW,
                  horizon: int = FORECAST_HORIZON):
    """Sliding windows of raw levels: X = data[i:i+window] flattened, y = next ``horizon`` rows."""
    X, y = [], []
    for i in range(len(data) - window - horizon + 1):
        X.append(data[i:i + window].flatten())
        y.append(data[i + window:i + window + horizon].flatten())
    return np.array(X), np.array(y)


def window_features(window: np.ndarray) -> np.ndarray:
    """Feature vector for one (window, 4) block of history."""
    last = window[-1]
    return np.concatenate([
        ((window - last) / SCALE).ravel(),
        last / SCALE,
        window.mean(axis=0) / SCALE,
        window.std(axis=0) / SCALE,
    ])


class GBRForecaster:
    name = "gbr"

    def __init__(self, window: int = GBR_WINDOW, horizon: int = FORECAST_HORIZON,
                 n_estimators: int = 200, max_depth: int = 3, learning_rate: float = 0.05):
        self.window = window
        self.horizon = horizon
        self.params = dict(n_estimators=n_estimators, max_depth=max_depth,
                           learning_rate=learning_rate, subsample=0.8,
                           loss="absolute_error", random_state=42)
        self._model = None
        self.training_info: dict = {}

    def is_ready(self) -> bool:
        return self._model is not None

    def _pad(self, history: np.ndarray) -> np.ndarray:
        history = np.asarray(history, dtype=float)
        if len(history) < self.window:
            pad = np.repeat(history[:1], self.window - len(history), axis=0)
            history = np.vstack([pad, history])
        return history[-self.window:]

    def fit(self, train, verbose: bool = True,
            max_windows: int | None = 40000) -> "GBRForecaster":
        """Fit on one series or a list of series (multi-VM training)."""
        series = train if isinstance(train, (list, tuple)) else [train]
        Xs, ys = [], []
        for tr in series:
            origins = np.arange(self.window, len(tr) - self.horizon + 1)
            Xs.append(np.stack([window_features(tr[t - self.window:t]) for t in origins]))
            ys.append(np.stack([(tr[t:t + self.horizon] - tr[t - 1]).ravel() for t in origins]))
        X, y = np.concatenate(Xs), np.concatenate(ys)
        if max_windows and len(X) > max_windows:
            keep = np.random.default_rng(42).choice(len(X), max_windows, replace=False)
            X, y = X[keep], y[keep]
        self.training_info = {"train_windows": int(len(X)), "train_vms": len(series)}
        if verbose:
            print(f"  GBR: {len(X):,} training windows from {len(series)} VM(s), "
                  f"{X.shape[1]} features → {y.shape[1]} outputs")
        self._model = MultiOutputRegressor(GradientBoostingRegressor(**self.params), n_jobs=-1)
        self._model.fit(X, y)
        return self

    def _forecast(self, windows: list[np.ndarray]) -> np.ndarray:
        X = np.stack([window_features(w) for w in windows])
        delta = self._model.predict(X).reshape(len(windows), self.horizon, N_FEATURES)
        last = np.stack([w[-1] for w in windows])[:, None, :]
        return np.clip(last + delta, 0, 100)

    def predict(self, history: np.ndarray) -> np.ndarray:
        return self._forecast([self._pad(history)])[0]

    def predict_batch(self, data: np.ndarray, origins) -> np.ndarray:
        windows = [self._pad(data[max(0, t - self.window):t]) for t in np.asarray(origins)]
        return self._forecast(windows)

    def save(self, directory: str | None = None):
        d = directory or MODEL_DIR
        os.makedirs(d, exist_ok=True)
        joblib.dump(self._model, os.path.join(d, "gbr_model.pkl"))
        with open(os.path.join(d, "gbr_meta.json"), "w") as fh:
            json.dump({"n_features": N_FEATURES, "window_size": self.window,
                       "forecast_horizon": self.horizon, "target": "change from last value",
                       "params": self.params, "training": self.training_info}, fh, indent=2)

    def load(self, directory: str | None = None) -> bool:
        d = directory or MODEL_DIR
        model_path = os.path.join(d, "gbr_model.pkl")
        if not os.path.exists(model_path):
            return False
        self._model = joblib.load(model_path)
        meta_path = os.path.join(d, "gbr_meta.json")
        if os.path.exists(meta_path):
            with open(meta_path) as fh:
                meta = json.load(fh)
            self.window = meta.get("window_size", self.window)
            self.training_info = meta.get("training", {})
            self.horizon = meta.get("forecast_horizon", self.horizon)
        return True
