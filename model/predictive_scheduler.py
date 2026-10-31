"""
model/predictive_scheduler.py
------------------------------
Predictive scheduler: sizes capacity for *forecast* demand.

At step t the decision only takes effect at t + 1 + provisioning_delay, so
the scheduler plans for the forecast peak over the steps it will cover:
    planned = max((forecast + margin)[delay:])     # forecast[0] is t+1

Adaptive safety margin (``margin_quantile``)
  Models trained for low average error under-predict sudden peaks, and
  peaks are what cause unmet demand. With a margin, the scheduler keeps its
  own recent forecast errors (the last ``margin_window`` steps, one day by
  default) and adds their ``margin_quantile`` (e.g. 90th percentile) of
  under-prediction, per horizon and resource. Only errors that have already
  been observed are used, so no future information leaks in. This is the
  idea behind online conformal prediction.

Optional anomaly headroom: if the anomaly detector flags the latest
observation, the target utilisation is lowered by ``anomaly_headroom``
(e.g. 0.70 → 0.63) for that decision.

The forecaster is pluggable:
  * default — live inference with ``model_type`` on the recent history
  * ``forecast_fn(history, t)`` — e.g. a lookup of precomputed forecasts in
    the offline experiments (same numbers, much faster)
"""

from __future__ import annotations

from collections import deque
from typing import Callable

import numpy as np

from model.config import FORECAST_HORIZON
from model.scheduler_base import BaseScheduler

MARGIN_WINDOW = 288      # one day of 5-minute steps
MARGIN_MIN_SAMPLES = 24  # two hours before the margin switches on


class PredictiveScheduler(BaseScheduler):
    scheduler_type = "predictive"

    def __init__(self, model_type: str = "gbr",
                 forecast_fn: Callable[[np.ndarray, int | None], np.ndarray] | None = None,
                 anomaly_detector=None, anomaly_headroom: float = 0.0,
                 margin_quantile: float | None = None, margin_window: int = MARGIN_WINDOW,
                 **kwargs):
        self.model_type = model_type
        self.forecast_fn = forecast_fn
        self.anomaly_detector = anomaly_detector
        self.anomaly_headroom = anomaly_headroom
        self.margin_quantile = margin_quantile
        self.margin_window = margin_window
        self.last_forecast: np.ndarray | None = None
        super().__init__(**kwargs)

    def reset(self):
        super().reset()
        self._anomaly_flag = False
        self._n_obs = 0
        self._pending: deque = deque(maxlen=FORECAST_HORIZON)   # (origin, raw forecast)
        self._errors = [deque(maxlen=self.margin_window) for _ in range(FORECAST_HORIZON)]
        if self.anomaly_detector is not None:
            self.anomaly_detector.reset()

    # ── observation ──────────────────────────────────────────────────────────
    def observe(self, demand) -> None:
        demand = np.asarray(demand, dtype=float)
        # Score earlier forecasts that targeted this step (index = _n_obs).
        for origin, fc in self._pending:
            h = self._n_obs - origin
            if 0 <= h < len(fc):
                self._errors[h].append(demand - fc[h])
        super().observe(demand)
        self._n_obs += 1
        if self.anomaly_detector is not None and self.anomaly_headroom > 0:
            self._anomaly_flag = bool(self.anomaly_detector.detect(demand))

    # ── margin ───────────────────────────────────────────────────────────────
    def current_margin(self) -> np.ndarray:
        """(horizon, 4) margin from recent under-predictions (0 if not enough yet)."""
        margin = np.zeros((FORECAST_HORIZON, 4))
        if self.margin_quantile is None:
            return margin
        for h, errs in enumerate(self._errors):
            if len(errs) >= MARGIN_MIN_SAMPLES:
                margin[h] = np.maximum(np.quantile(np.array(errs), self.margin_quantile, axis=0), 0.0)
        return margin

    # ── decision ─────────────────────────────────────────────────────────────
    def _forecast(self, t: int | None) -> np.ndarray:
        if self.forecast_fn is not None:
            return np.asarray(self.forecast_fn(self.history, t), dtype=float)
        from model.inference import predict_array
        return predict_array(self.model_type, self.history)

    def planned_demand(self, t: int | None):
        try:
            forecast = self._forecast(t)
            self._pending.append((self._n_obs, forecast))
            adjusted = forecast + self.current_margin()[: len(forecast)]
            self.last_forecast = adjusted
            planned = adjusted[self.provisioning_delay:].max(axis=0)
        except (FileNotFoundError, RuntimeError, ValueError):
            # No trained model: fall back to the last observation (= reactive).
            planned = np.asarray(self._history[-1], dtype=float)
        util = self.target_util
        if self._anomaly_flag:
            util = self.target_util * (1.0 - self.anomaly_headroom)
        return planned, util
