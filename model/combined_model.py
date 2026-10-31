"""
model/combined_model.py
------------------------
Adaptive ensemble of the CNN-BiLSTM and GBR forecasters.

Idea
  Neither model is best everywhere: on unseen VMs the CNN-BiLSTM can be
  excellent on one workload and poor on another. The ensemble therefore
  re-weights the two models *online*, per resource and per horizon, from the
  errors each has just made on the same VM.

Weights at forecast origin t (history = rows before t)
  1. Backtest both components inside the history: forecasts made at the last
     W origins (t-W … t-1). Only errors whose targets are already observed
     (origin + h ≤ t-1) are used, so nothing from the future leaks in.
  2. For each horizon h and resource r, compare mean absolute errors:
         w_lstm[h, r] = 1 / (1 + (e_lstm / e_gbr) ** power)
     power → ∞ picks the recently better model; power = 1 is inverse-MAE.
  3. With no usable errors (very short history) the prior weights are used:
     inverse validation MAE per resource, set in ``fit``.

Settings
  W is limited by the 64-row history the API passes: each backtest forecast
  needs the LSTM's full input window, so W = 64 − 45 = 19 origins. ``power``
  is chosen in ``fit`` on the validation segment (never the test segment).
  On the validation segments of 31 Bitbrains VMs, power 8 and per-horizon
  weights gave the lowest MAE of the variants tried (see the project docs).

Interface (same as every forecaster)
  predict(history) -> (5, 4)
  predict_batch(data, origins, lstm_pred=None, gbr_pred=None) -> (n, 5, 4)
"""

from __future__ import annotations

import json
import os

import numpy as np

from model.config import CONTEXT_SIZE, FORECAST_HORIZON, MODEL_DIR, RESOURCE_NAMES

DEFAULT_POWER = 8.0
POWER_GRID = (2.0, 4.0, 8.0, 16.0)
MAX_RECENT = 19


def _as_list(x):
    if x is None:
        return []
    return list(x) if isinstance(x, (list, tuple)) else [x]


class CombinedForecaster:
    name = "combined"

    def __init__(self, lstm=None, gbr=None, power: float = DEFAULT_POWER,
                 recent: int = MAX_RECENT, context: int = CONTEXT_SIZE,
                 horizon: int = FORECAST_HORIZON):
        if lstm is None:
            from model.lstm_model import LSTMForecaster
            lstm = LSTMForecaster()
        if gbr is None:
            from model.gbr_model import GBRForecaster
            gbr = GBRForecaster()
        self.lstm = lstm
        self.gbr = gbr
        self.power = float(power)
        self.recent = int(recent)
        self.context = int(context)
        self.horizon = int(horizon)
        self.prior = np.full(len(RESOURCE_NAMES), 0.5)   # prior w_lstm per resource
        self._ready = False
        self.training_info: dict = {}

    # ── helpers ───────────────────────────────────────────────────────────────
    @property
    def min_history(self) -> int:
        """Rows a component needs for a forecast without padding."""
        need = [getattr(self.lstm, "min_history", 0), getattr(self.gbr, "window", 0)]
        return int(max(need))

    def _n_recent(self, t: int) -> int:
        """Backtest origins usable at origin t (same rule in predict and predict_batch)."""
        available = min(t, self.context)
        return int(max(0, min(self.recent, available - self.min_history)))

    def _weights(self, t: int, lstm_at, gbr_at, actual_at) -> np.ndarray:
        """(H, 4) LSTM weights at origin t.

        lstm_at(o)/gbr_at(o) return the (H, 4) forecast made at origin o;
        actual_at(i) returns the observed row i.
        """
        H = self.horizon
        n = self._n_recent(t)
        w = np.tile(self.prior, (H, 1)).astype(float)
        if n == 0:
            return w
        err_l = np.zeros((H, w.shape[1]))
        err_g = np.zeros_like(err_l)
        cnt = np.zeros(H)
        for o in range(t - n, t):
            fl, fg = lstm_at(o), gbr_at(o)
            for h in range(H):
                if o + h > t - 1:
                    break
                a = actual_at(o + h)
                err_l[h] += np.abs(fl[h] - a)
                err_g[h] += np.abs(fg[h] - a)
                cnt[h] += 1
        for h in range(H):
            if cnt[h] == 0:
                continue
            el = err_l[h] / cnt[h] + 1e-6
            eg = err_g[h] / cnt[h] + 1e-6
            w[h] = 1.0 / (1.0 + (el / eg) ** self.power)
        return w

    # ── training (sets prior weights and chooses `power` on validation) ──────
    def fit(self, train, val, verbose: bool = True, lstm=None, gbr=None, **_unused) -> dict:
        """``arima=`` from older callers is accepted and ignored."""
        if lstm is not None:
            self.lstm = lstm
        elif not self.lstm.is_ready() and not self.lstm.load():
            raise RuntimeError("Train the CNN-BiLSTM before the combined model.")
        if gbr is not None:
            self.gbr = gbr
        elif not self.gbr.is_ready() and not self.gbr.load():
            raise RuntimeError("Train GBR before the combined model.")

        trains, vals = _as_list(train), _as_list(val)
        if len(trains) != len(vals):
            raise ValueError("train and val must be paired (one of each per series).")

        H = self.horizon
        series = []
        for tr, va in zip(trains, vals):
            full = np.vstack([tr, va]).astype(float)
            lo = len(tr)
            origins = np.arange(lo, len(full) - H + 1)
            if len(origins) == 0:
                continue
            extra = np.arange(max(1, lo - self.recent), len(full) - H + 1)
            series.append((full, origins, extra,
                           self.lstm.predict_batch(full, extra),
                           self.gbr.predict_batch(full, extra)))
        if not series:
            raise ValueError("Validation segment too short for the combined model.")

        # Prior: inverse validation MAE per resource (pooled over all series).
        abs_l, abs_g = [], []
        for full, origins, extra, lp, gp in series:
            idx = np.searchsorted(extra, origins)
            act = np.stack([full[t:t + H] for t in origins])
            abs_l.append(np.abs(lp[idx] - act).reshape(-1, act.shape[-1]))
            abs_g.append(np.abs(gp[idx] - act).reshape(-1, act.shape[-1]))
        mae_l = np.concatenate(abs_l).mean(axis=0) + 1e-6
        mae_g = np.concatenate(abs_g).mean(axis=0) + 1e-6
        self.prior = (1 / mae_l) / (1 / mae_l + 1 / mae_g)

        # Choose `power` by validation MAE of the ensemble itself.
        scores = {}
        for p in POWER_GRID:
            self.power = p
            errs = []
            for full, origins, extra, lp, gp in series:
                pred = self.predict_batch(full, origins, _cache=(extra, lp, gp))
                act = np.stack([full[t:t + H] for t in origins])
                errs.append(np.abs(pred - act).mean())
            scores[p] = float(np.mean(errs))
        self.power = min(scores, key=scores.get)

        self._ready = True
        self.training_info = {
            "components": ["lstm", "gbr"],
            "weighting": "per-horizon, per-resource; w_lstm = 1/(1+(e_lstm/e_gbr)^power) "
                         "from errors over the last `recent` origins; prior = inverse val MAE",
            "recent": self.recent,
            "power": self.power,
            "val_mae_by_power": {str(k): round(v, 4) for k, v in scores.items()},
            "prior_w_lstm": {n: round(float(w), 4) for n, w in zip(RESOURCE_NAMES, self.prior)},
            "val_mae_lstm": round(float(mae_l.mean()), 4),
            "val_mae_gbr": round(float(mae_g.mean()), 4),
            "val_series": len(series),
        }
        if verbose:
            print(f"  Combined: prior w_lstm={np.round(self.prior, 3)}  "
                  f"power={self.power} (val MAE by power: {self.training_info['val_mae_by_power']})")
        return self.training_info

    # ── inference ─────────────────────────────────────────────────────────────
    def predict(self, history: np.ndarray) -> np.ndarray:
        if not self._ready:
            raise RuntimeError("Combined model not trained.")
        history = np.asarray(history, dtype=float)[-self.context:]
        t = len(history)
        n = self._n_recent(t)
        origins = np.arange(t - n, t + 1)
        lp = self.lstm.predict_batch(history, origins)
        gp = self.gbr.predict_batch(history, origins)
        w = self._weights(t, lambda o: lp[o - (t - n)], lambda o: gp[o - (t - n)],
                          lambda i: history[i])
        return w * lp[-1] + (1 - w) * gp[-1]

    def predict_batch(self, data: np.ndarray, origins, lstm_pred=None, gbr_pred=None,
                      _cache=None, **_unused) -> np.ndarray:
        """Forecasts at many origins. Component forecasts at ``origins`` may be passed
        in; forecasts at the extra backtest origins are computed here."""
        if not self._ready and _cache is None:
            raise RuntimeError("Combined model not trained.")
        data = np.asarray(data, dtype=float)
        origins = np.asarray(origins, dtype=int)
        if len(origins) == 0:
            return np.zeros((0, self.horizon, data.shape[1]))

        if _cache is not None:
            all_o, lp_all, gp_all = _cache
        else:
            need = set()
            for t in origins:
                n = self._n_recent(int(t))
                need.update(range(int(t) - n, int(t) + 1))
            all_o = np.array(sorted(need), dtype=int)
            lp_all = np.zeros((len(all_o), self.horizon, data.shape[1]))
            gp_all = np.zeros_like(lp_all)
            given = np.isin(all_o, origins)
            pos_in_origins = {int(o): i for i, o in enumerate(origins)}
            if lstm_pred is not None:
                lp_all[given] = np.asarray(lstm_pred)[[pos_in_origins[int(o)] for o in all_o[given]]]
            if gbr_pred is not None:
                gp_all[given] = np.asarray(gbr_pred)[[pos_in_origins[int(o)] for o in all_o[given]]]
            todo_l = ~given if lstm_pred is not None else np.ones(len(all_o), bool)
            todo_g = ~given if gbr_pred is not None else np.ones(len(all_o), bool)
            if todo_l.any():
                lp_all[todo_l] = self.lstm.predict_batch(data, all_o[todo_l])
            if todo_g.any():
                gp_all[todo_g] = self.gbr.predict_batch(data, all_o[todo_g])

        index = {int(o): i for i, o in enumerate(all_o)}
        out = np.zeros((len(origins), self.horizon, data.shape[1]))
        for k, t in enumerate(origins):
            t = int(t)
            w = self._weights(t, lambda o: lp_all[index[o]], lambda o: gp_all[index[o]],
                              lambda i: data[i])
            out[k] = w * lp_all[index[t]] + (1 - w) * gp_all[index[t]]
        return out

    # ── persistence ───────────────────────────────────────────────────────────
    @property
    def w_lstm(self) -> dict:
        """Prior LSTM weight per resource (kept for older callers)."""
        return {n: float(w) for n, w in zip(RESOURCE_NAMES, self.prior)}

    def save(self, directory: str | None = None):
        d = directory or MODEL_DIR
        os.makedirs(d, exist_ok=True)
        meta = {
            "model_type": "adaptive_ensemble",
            "components": ["lstm", "gbr"],
            "power": self.power,
            "recent": self.recent,
            "prior_w_lstm": {n: round(float(w), 6) for n, w in zip(RESOURCE_NAMES, self.prior)},
            "training": self.training_info,
        }
        with open(os.path.join(d, "combined_meta.json"), "w") as fh:
            json.dump(meta, fh, indent=2)

    def load(self, directory: str | None = None) -> bool:
        d = directory or MODEL_DIR
        path = os.path.join(d, "combined_meta.json")
        lstm_ok = self.lstm.load(d)
        gbr_ok = self.gbr.load(d)
        if not os.path.exists(path):
            self._ready = False
            return False
        with open(path) as fh:
            meta = json.load(fh)
        if meta.get("model_type") != "adaptive_ensemble":
            # Old LSTM+ARIMA metadata: needs retraining.
            self._ready = False
            return False
        self.power = float(meta.get("power", DEFAULT_POWER))
        self.recent = int(meta.get("recent", MAX_RECENT))
        prior = meta.get("prior_w_lstm", {})
        self.prior = np.array([prior.get(n, 0.5) for n in RESOURCE_NAMES], dtype=float)
        self.training_info = meta.get("training", {})
        self._ready = bool(lstm_ok and gbr_ok)
        return self._ready

    def is_ready(self) -> bool:
        return self._ready
