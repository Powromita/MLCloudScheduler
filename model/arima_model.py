"""
model/arima_model.py
---------------------
Per-resource ARIMA forecaster.

Training (training segment only):
  1. For each resource, choose (p, d, q) by AIC over p∈0..3, d∈0..1, q∈0..2.
  2. Fit that order's parameters.

Forecasting:
  The fitted parameters are fixed. For each forecast the Kalman filter is run
  over the recent history with those parameters and projected 5 steps ahead.
  This is fast and means the model never re-estimates anything on test data.
"""

from __future__ import annotations

import itertools
import json
import os
import warnings

import numpy as np

from model.config import FORECAST_HORIZON, MODEL_DIR, RESOURCE_NAMES

ORDER_GRID = list(itertools.product(range(4), range(2), range(3)))
FIT_LENGTH = 1500       # most recent training steps used for order selection/fit
HISTORY_LENGTH = 64     # history the filter runs over at forecast time


def _arima(series, order):
    from statsmodels.tsa.arima.model import ARIMA
    return ARIMA(np.asarray(series, dtype=float), order=order)


def _quiet():
    ctx = warnings.catch_warnings()
    ctx.__enter__()
    warnings.simplefilter("ignore")
    return ctx


class ARIMAForecaster:
    name = "arima"

    def __init__(self, order: tuple = (2, 1, 2), n_features: int = 4,
                 horizon: int = FORECAST_HORIZON):
        self.default_order = tuple(order)
        self.n_features = n_features
        self.horizon = horizon
        self._orders: list[tuple] = [self.default_order] * n_features
        self._params: list[list[float] | None] = [None] * n_features
        self._ready = False
        self.training_info: dict = {}

    # ── training ──────────────────────────────────────────────────────────────
    def fit(self, train: np.ndarray, verbose: bool = True) -> dict:
        if train.ndim == 1:
            train = train.reshape(-1, 1)
        self.n_features = train.shape[1]
        self._orders = [self.default_order] * self.n_features
        self._params = [None] * self.n_features
        series_all = train[-FIT_LENGTH:]
        info = {}

        for f in range(self.n_features):
            series = series_all[:, f]
            name = RESOURCE_NAMES[f] if f < len(RESOURCE_NAMES) else f"feat{f}"
            best = (float("inf"), None, None)
            ctx = _quiet()
            try:
                for order in ORDER_GRID:
                    try:
                        res = _arima(series, order).fit()
                    except Exception:
                        continue
                    if np.isfinite(res.aic) and res.aic < best[0]:
                        best = (res.aic, order, res.params)
            finally:
                ctx.__exit__(None, None, None)

            if best[1] is not None:
                self._orders[f] = tuple(best[1])
                self._params[f] = [float(p) for p in best[2]]
            info[name] = {"order": list(self._orders[f]),
                          "aic": None if best[1] is None else round(float(best[0]), 2)}
            if verbose:
                print(f"  ARIMA [{name}] order={self._orders[f]}  AIC={info[name]['aic']}")

        self._ready = True
        self.training_info = info
        return info

    # ── forecasting ───────────────────────────────────────────────────────────
    def _forecast_channel(self, series: np.ndarray, f: int, steps: int) -> np.ndarray:
        order = self._orders[f] if f < len(self._orders) else self.default_order
        params = self._params[f] if f < len(self._params) else None
        ctx = _quiet()
        try:
            model = _arima(series, order)
            res = model.filter(params) if params is not None else model.fit()
            out = np.asarray(res.forecast(steps=steps), dtype=float)
        except Exception:
            out = np.repeat(series[-1], steps)
        finally:
            ctx.__exit__(None, None, None)
        if not np.all(np.isfinite(out)):
            out = np.repeat(series[-1], steps)
        return np.clip(out, 0, 100)

    def predict(self, history: np.ndarray, steps: int | None = None) -> np.ndarray:
        if not self._ready:
            raise RuntimeError("ARIMA not trained. Call fit() or load() first.")
        steps = steps or self.horizon
        history = np.asarray(history, dtype=float)
        if history.ndim == 1:
            history = history.reshape(-1, 1)
        history = history[-HISTORY_LENGTH:]
        result = np.zeros((steps, self.n_features))
        for f in range(min(history.shape[1], self.n_features)):
            result[:, f] = self._forecast_channel(history[:, f], f, steps)
        return result

    def predict_batch(self, data: np.ndarray, origins) -> np.ndarray:
        return np.stack([self.predict(data[max(0, t - HISTORY_LENGTH):t]) for t in origins])

    # ── persistence ───────────────────────────────────────────────────────────
    def save(self, directory: str | None = None):
        d = directory or MODEL_DIR
        os.makedirs(d, exist_ok=True)
        meta = {
            "model_type": "ARIMA",
            "orders": [list(o) for o in self._orders],
            "params": self._params,
            "n_features": self.n_features,
            "history_length": HISTORY_LENGTH,
            "training": self.training_info,
        }
        with open(os.path.join(d, "arima_meta.json"), "w") as fh:
            json.dump(meta, fh, indent=2)

    def load(self, directory: str | None = None) -> bool:
        d = directory or MODEL_DIR
        path = os.path.join(d, "arima_meta.json")
        if not os.path.exists(path):
            return False
        with open(path) as fh:
            meta = json.load(fh)
        self.n_features = meta.get("n_features", 4)
        self._orders = [tuple(o) for o in meta.get("orders", [self.default_order] * self.n_features)]
        self._params = meta.get("params") or [None] * self.n_features
        self.training_info = meta.get("training", {})
        self._ready = True
        return True

    def is_ready(self) -> bool:
        return self._ready
