"""
model/forecast_eval.py
----------------------
The one place forecast accuracy is computed. Training, the API, and the
offline experiments all call this, so every reported number means the same
thing.

Definitions (all on the 0–100 percentage-point scale):
  {resource}_mae / _rmse / _r2  per resource, pooled over the 5 horizons
  mae, rmse        macro average over the four resources
  r2               CPU R² (CPU is the signal that drives scaling; R² is not
                   reported as a headline for network/disk because they are
                   near zero most of the time and R² is unstable there)
  accuracy         share of forecasts within ±5 pp of the actual value
  skill            1 − MAE_model / MAE_persistence (>0 means it beats "repeat
                   the last value"; computed on the same windows)
  horizon_mae      macro MAE at t+1 … t+5
"""

from __future__ import annotations

import numpy as np

from model.config import FORECAST_HORIZON, HIT_TOLERANCE_PP, RESOURCE_NAMES


def forecast_origins(n_steps: int, start: int, end: int, stride: int = 1,
                     min_origin: int = 1, horizon: int = FORECAST_HORIZON) -> np.ndarray:
    """Origins ``t`` whose targets ``t … t+horizon-1`` all lie in ``[start, end)``."""
    end = min(end, n_steps)
    return np.arange(max(start, min_origin), end - horizon + 1, max(1, int(stride)))


def targets(data: np.ndarray, origins, horizon: int = FORECAST_HORIZON) -> np.ndarray:
    return np.stack([data[t:t + horizon] for t in origins])


def _r2(y: np.ndarray, p: np.ndarray) -> float:
    ss_tot = float(np.sum((y - y.mean()) ** 2))
    if ss_tot < 1e-12:
        return float("nan")
    return 1.0 - float(np.sum((y - p) ** 2)) / ss_tot


def compute_metrics(actual: np.ndarray, pred: np.ndarray,
                    baseline_pred: np.ndarray | None = None) -> dict:
    """Metrics for arrays shaped (windows, horizon, 4)."""
    err = pred - actual
    out: dict = {"n_windows": int(len(actual))}
    maes, rmses = [], []
    for i, name in enumerate(RESOURCE_NAMES):
        e = err[..., i]
        mae = float(np.mean(np.abs(e)))
        rmse = float(np.sqrt(np.mean(e ** 2)))
        out[f"{name}_mae"] = round(mae, 4)
        out[f"{name}_rmse"] = round(rmse, 4)
        r2 = _r2(actual[..., i].ravel(), pred[..., i].ravel())
        out[f"{name}_r2"] = None if np.isnan(r2) else round(r2, 4)
        maes.append(mae)
        rmses.append(rmse)

    out["mae"] = round(float(np.mean(maes)), 4)
    out["rmse"] = round(float(np.mean(rmses)), 4)
    out["r2"] = out["cpu_r2"]
    out["accuracy"] = round(float(np.mean(np.abs(err) <= HIT_TOLERANCE_PP)), 4)
    out["horizon_mae"] = [round(float(np.mean(np.abs(err[:, h, :]))), 4)
                          for h in range(err.shape[1])]
    if baseline_pred is not None:
        base_mae = float(np.mean([np.mean(np.abs(baseline_pred[..., i] - actual[..., i]))
                                  for i in range(len(RESOURCE_NAMES))]))
        out["skill"] = round(1.0 - out["mae"] / base_mae, 4) if base_mae > 0 else None
    return out


def collect_forecasts(data: np.ndarray, origins, models) -> dict[str, np.ndarray]:
    """Run every model in ``models`` on the same origins (reusing LSTM/GBR for Combined)."""
    from model.inference import get_model, predict_batch

    preds: dict[str, np.ndarray] = {}
    for mt in models:
        if mt == "combined" and "lstm" in preds and "gbr" in preds:
            preds[mt] = np.clip(get_model("combined").predict_batch(
                data, origins, lstm_pred=preds["lstm"], gbr_pred=preds["gbr"]), 0, 100)
        else:
            preds[mt] = predict_batch(mt, data, origins)
    return preds


def evaluate_segment(data: np.ndarray, start: int, end: int, models,
                     stride: int = 1) -> tuple[dict, dict]:
    """Evaluate ``models`` (plus persistence) on forecasts whose targets lie in ``[start, end)``.

    Returns ``(metrics_by_model, predictions_by_model)``.
    """
    order = ["persistence"] + [m for m in models if m != "persistence"]
    # Components before Combined so their forecasts are reused.
    order.sort(key=lambda m: {"nlinear": 1, "gbr": 1, "lstm": 2, "arima": 3, "combined": 4}.get(m, 0))
    origins = forecast_origins(len(data), start, end, stride)
    actual = targets(data, origins)
    preds = collect_forecasts(data, origins, order)
    metrics = {mt: compute_metrics(actual, preds[mt], preds["persistence"]) for mt in order}
    preds["actual"] = actual
    preds["origins"] = origins
    return metrics, preds
