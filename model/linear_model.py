"""
model/linear_model.py
---------------------
NLinear baseline (Zeng et al., "Are Transformers Effective for Time Series
Forecasting?", 2022): one linear layer per resource.

Input:  the last 64 steps of a resource, minus the last value
Output: the change from the last value over the next 5 steps
Fitted with ridge regression on the same multi-VM training pool as the
CNN-BiLSTM. It answers a question reviewers ask of any deep forecaster:
does it beat a well-normalised linear model?
"""

from __future__ import annotations

import json
import os

import joblib
import numpy as np

from model.config import CONTEXT_SIZE, FORECAST_HORIZON, MODEL_DIR, N_FEATURES


class NLinearForecaster:
    name = "nlinear"

    def __init__(self, window: int = CONTEXT_SIZE, horizon: int = FORECAST_HORIZON,
                 alpha: float = 1.0):
        self.window = window
        self.horizon = horizon
        self.alpha = alpha
        self._coef = None        # (F, window, horizon)
        self._intercept = None   # (F, horizon)
        self.training_info: dict = {}

    def is_ready(self) -> bool:
        return self._coef is not None

    def _windows(self, data: np.ndarray, origins) -> np.ndarray:
        data = np.asarray(data, dtype=float)
        origins = np.asarray(origins)
        idx = origins[:, None] + np.arange(-self.window, 0)[None, :]
        idx = np.clip(idx, 0, None)                       # pad the start by repeating row 0
        return data[idx]                                  # (n, window, F)

    def fit(self, train, verbose: bool = True) -> "NLinearForecaster":
        from sklearn.linear_model import Ridge

        series = train if isinstance(train, (list, tuple)) else [train]
        Xs, ys = [], []
        for s in series:
            o = np.arange(self.window, len(s) - self.horizon + 1)
            w = self._windows(s, o)
            last = w[:, -1:, :]
            Xs.append(w - last)
            ys.append(np.stack([s[t:t + self.horizon] for t in o]) - last)
        X, y = np.concatenate(Xs), np.concatenate(ys)    # (n, W, F), (n, H, F)
        self._coef = np.zeros((N_FEATURES, self.window, self.horizon))
        self._intercept = np.zeros((N_FEATURES, self.horizon))
        for f in range(N_FEATURES):
            r = Ridge(alpha=self.alpha).fit(X[:, :, f], y[:, :, f])
            self._coef[f] = r.coef_.T
            self._intercept[f] = r.intercept_
        self.training_info = {"train_windows": int(len(X)), "train_vms": len(series),
                              "alpha": self.alpha}
        if verbose:
            print(f"  NLinear: {len(X):,} windows from {len(series)} VM(s)")
        return self

    def _forecast(self, w: np.ndarray) -> np.ndarray:
        last = w[:, -1, :]                                # (n, F)
        rel = w - last[:, None, :]
        delta = np.einsum("nwf,fwh->nhf", rel, self._coef) + self._intercept.T[None]
        return np.clip(last[:, None, :] + delta, 0, 100)

    def predict(self, history: np.ndarray) -> np.ndarray:
        h = np.asarray(history, dtype=float)
        return self._forecast(self._windows(h, [len(h)]))[0]

    def predict_batch(self, data: np.ndarray, origins) -> np.ndarray:
        return self._forecast(self._windows(data, origins))

    def save(self, directory: str | None = None):
        d = directory or MODEL_DIR
        os.makedirs(d, exist_ok=True)
        joblib.dump({"coef": self._coef, "intercept": self._intercept},
                    os.path.join(d, "nlinear_model.pkl"))
        with open(os.path.join(d, "nlinear_meta.json"), "w") as fh:
            json.dump({"window": self.window, "horizon": self.horizon, "alpha": self.alpha,
                       "training": self.training_info}, fh, indent=2)

    def load(self, directory: str | None = None) -> bool:
        d = directory or MODEL_DIR
        p = os.path.join(d, "nlinear_model.pkl")
        if not os.path.exists(p):
            return False
        obj = joblib.load(p)
        self._coef, self._intercept = obj["coef"], obj["intercept"]
        meta = os.path.join(d, "nlinear_meta.json")
        if os.path.exists(meta):
            with open(meta) as fh:
                m = json.load(fh)
            self.window, self.horizon = m["window"], m["horizon"]
            self.training_info = m.get("training", {})
        return True
