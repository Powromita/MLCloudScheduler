"""
model/baselines.py
------------------
Naive reference forecasters. A learned model is only useful if it beats these.

* persistence     – every future step equals the last observed value
* moving_average  – every future step equals the mean of the last 6 values (30 min)

Both share the forecaster interface used across the project:
    predict(history)              -> (horizon, 4)
    predict_batch(data, origins)  -> (len(origins), horizon, 4)
where a forecast made at origin ``t`` may only read ``data[:t]``.
"""

from __future__ import annotations

import numpy as np

from model.config import FORECAST_HORIZON

MOVING_AVERAGE_WINDOW = 6


class PersistenceForecaster:
    name = "persistence"

    def __init__(self, horizon: int = FORECAST_HORIZON):
        self.horizon = horizon

    def is_ready(self) -> bool:
        return True

    def predict(self, history: np.ndarray) -> np.ndarray:
        history = np.asarray(history, dtype=float)
        return np.repeat(history[-1:], self.horizon, axis=0)

    def predict_batch(self, data: np.ndarray, origins) -> np.ndarray:
        origins = np.asarray(origins)
        last = data[origins - 1]
        return np.repeat(last[:, None, :], self.horizon, axis=1)


class MovingAverageForecaster:
    name = "moving_average"

    def __init__(self, window: int = MOVING_AVERAGE_WINDOW, horizon: int = FORECAST_HORIZON):
        self.window = window
        self.horizon = horizon

    def is_ready(self) -> bool:
        return True

    def predict(self, history: np.ndarray) -> np.ndarray:
        history = np.asarray(history, dtype=float)
        mean = history[-self.window:].mean(axis=0, keepdims=True)
        return np.repeat(mean, self.horizon, axis=0)

    def predict_batch(self, data: np.ndarray, origins) -> np.ndarray:
        csum = np.vstack([np.zeros((1, data.shape[1])), np.cumsum(data, axis=0)])
        origins = np.asarray(origins)
        lo = np.maximum(origins - self.window, 0)
        mean = (csum[origins] - csum[lo]) / (origins - lo)[:, None]
        return np.repeat(mean[:, None, :], self.horizon, axis=1)
