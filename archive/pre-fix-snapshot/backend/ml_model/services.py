"""Application services for training, inference, and model comparison."""

import sys, os, json
from datetime import datetime, timezone

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import logging
import numpy as np
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from .models import ModelTrainingRun, ModelComparisonResult
from .constants import (
    MODEL_NAMES,
    RESOURCE_METRIC_PREFIXES,
    RESOURCE_NAMES,
    WORKLOAD_PATTERN,
)
from .inference_service import run_inference, run_inference_all
from .status_service import get_model_status

logger = logging.getLogger(__name__)


def _build_multivariate_data(steps: int = 600, seed: int = 42) -> np.ndarray:
    """Load a contiguous Bitbrains training slice for API training."""
    from model.workload_generator import generate_multivariate
    return generate_multivariate(WORKLOAD_PATTERN, steps=steps, seed=seed)


def _generate_workload(pattern: str, steps: int, seed: int) -> np.ndarray:
    """Load the requested contiguous Bitbrains evaluation slice."""
    from model.workload_generator import generate_multivariate
    return generate_multivariate(WORKLOAD_PATTERN, steps=max(steps, 200), seed=seed)


# ── Training ──────────────────────────────────────────────────────────────────
def trigger_training(model_type: str = "gbr") -> ModelTrainingRun:
    record = ModelTrainingRun.objects.create(model_type=model_type, status="running")
    try:
        metrics = _run_training(model_type)
        if metrics:
            record.rmse      = float(metrics["rmse"])   if metrics.get("rmse")  is not None else None
            record.mae       = float(metrics["mae"])    if metrics.get("mae")   is not None else None
            record.r2        = float(metrics["r2"])     if metrics.get("r2")    is not None else None
            record.accuracy   = float(metrics["accuracy"]) if metrics.get("accuracy") is not None else None
            record.status    = "completed"
            # Store extra info (per-resource metrics, weights, etc.)
            extra = {}
            for k, v in metrics.items():
                if k not in ("rmse", "mae", "r2", "training_time"):
                    if isinstance(v, (int, float)):
                        extra[k] = float(v)
                    elif isinstance(v, dict):
                        extra[k] = {dk: float(dv) for dk, dv in v.items()
                                    if isinstance(dv, (int, float))}
            if extra:
                record.extra_info = extra
        else:
            record.status    = "failed"
            record.error_msg = "Training returned no metrics"
    except Exception as exc:
        logger.exception("Model training error")
        record.status    = "failed"
        record.error_msg = str(exc)[:500]
    finally:
        try:
            from model.inference import invalidate_cache
            invalidate_cache(model_type)
        except Exception:
            pass

    record.finished_at = datetime.now(tz=timezone.utc)
    record.save()
    return record


def trigger_train_all() -> list[ModelTrainingRun]:
    """Train all 4 models sequentially. Returns a list of run records."""
    records = []
    for mt in MODEL_NAMES:
        records.append(trigger_training(mt))
    return records


def _run_training(model_type: str) -> dict | None:
    if model_type == "gbr":
        from model.train_gbr import train
        return train()

    if model_type == "lstm":
        from model.train_lstm import train
        return train()

    if model_type == "arima":
        from model.train_arima import train
        return train()

    if model_type == "combined":
        from model.combined_model import CombinedForecaster
        data = _build_multivariate_data()
        m = CombinedForecaster()
        # Get per-resource metrics from latest training runs
        lstm_run  = ModelTrainingRun.objects.filter(model_type="lstm", status="completed").first()
        arima_run = ModelTrainingRun.objects.filter(model_type="arima", status="completed").first()

        lstm_metrics = None
        arima_metrics = None
        if lstm_run and lstm_run.r2 is not None:
            lstm_metrics = {"rmse": lstm_run.rmse, "mae": lstm_run.mae, "r2": lstm_run.r2}
            # Include per-resource metrics from extra_info
            if lstm_run.extra_info:
                lstm_metrics.update(lstm_run.extra_info)
        if arima_run and arima_run.r2 is not None:
            arima_metrics = {"rmse": arima_run.rmse, "mae": arima_run.mae, "r2": arima_run.r2}
            if arima_run.extra_info:
                arima_metrics.update(arima_run.extra_info)

        metrics = m.fit(data, verbose=False, lstm_metrics=lstm_metrics, arima_metrics=arima_metrics)
        m.save()
        return metrics

    raise ValueError(f"Unknown model_type: {model_type}")


# ── Model Comparison (LIVE metrics on same workload) ─────────────────────────
def _compute_live_metrics(workload_mv: np.ndarray, model_type: str,
                          window_size: int = 20, horizon: int = 5) -> dict:
    """
    Compute LIVE R², RMSE, MAE for a model on the given workload using
    a proper sliding window evaluation. This ensures all models are
    evaluated on the EXACT same data — no stale DB values.

    Returns per-resource and overall metrics.
    """
    from model.inference import predict, model_is_ready

    if not model_is_ready(model_type):
        return {"r2": None, "rmse": None, "mae": None, "ready": False,
                **{
                    f"{prefix}_{metric}": None
                    for prefix in RESOURCE_METRIC_PREFIXES
                    for metric in ("r2", "rmse")
                }}

    n = len(workload_mv)
    start = int(n * 0.2)
    end = int(n * 0.8)

    actuals = {resource: [] for resource in RESOURCE_NAMES}
    predictions = {resource: [] for resource in RESOURCE_NAMES}

    # Sliding window evaluation: predict HORIZON steps ahead
    for t in range(start + window_size, end - horizon):
        window = workload_mv[:t + 1]
        actual_idx = t + horizon

        if actual_idx >= n:
            break

        try:
            result = predict(model_type=model_type, window=window)
            for resource_index, resource in enumerate(RESOURCE_NAMES):
                predictions[resource].append(float(result[resource][-1]))
                actuals[resource].append(float(workload_mv[actual_idx, resource_index]))
        except Exception:
            continue

    if len(actuals["cpu"]) < 10:
        return {"r2": None, "rmse": None, "mae": None, "ready": True,
                **{
                    f"{prefix}_{metric}": None
                    for prefix in RESOURCE_METRIC_PREFIXES
                    for metric in ("r2", "rmse")
                }}

    actual_arrays = {resource: np.array(values) for resource, values in actuals.items()}
    prediction_arrays = {
        resource: np.array(values) for resource, values in predictions.items()
    }

    # Overall: combine all resources
    a_all = np.concatenate([actual_arrays[resource] for resource in RESOURCE_NAMES])
    p_all = np.concatenate([prediction_arrays[resource] for resource in RESOURCE_NAMES])

    overall_r2 = float(r2_score(a_all, p_all))
    overall_rmse = float(np.sqrt(mean_squared_error(a_all, p_all)))
    overall_mae = float(mean_absolute_error(a_all, p_all))

    # Accuracy: percentage of predictions within relative tolerance (10%)
    try:
        within_tol = np.isclose(p_all, a_all, rtol=0.10, atol=1e-3)
        accuracy = float(np.mean(within_tol))
    except Exception:
        accuracy = 0.0

    return {
        "r2": round(overall_r2, 4),
        "rmse": round(overall_rmse, 4),
        "mae": round(overall_mae, 4),
        "accuracy": round(accuracy, 4),
        **{
            f"{prefix}_r2": round(
                float(r2_score(actual_arrays[resource], prediction_arrays[resource])), 4
            )
            for resource, prefix in zip(RESOURCE_NAMES, RESOURCE_METRIC_PREFIXES)
        },
        **{
            f"{prefix}_rmse": round(
                float(np.sqrt(mean_squared_error(
                    actual_arrays[resource], prediction_arrays[resource]
                ))), 4
            )
            for resource, prefix in zip(RESOURCE_NAMES, RESOURCE_METRIC_PREFIXES)
        },
        "ready": True,
    }


def compare_all_models(pattern: str = "bitbrains_trace", steps: int = 300, seed: int = 0) -> dict:
    """
    Evaluate all 4 models on the SAME workload using LIVE inference.
    All metrics are computed on the fly — no stale DB values.
    """
    from model.inference import predict, model_is_ready

    workload_mv = _generate_workload(pattern, steps, seed)

    # ── Compute LIVE metrics for all 4 models on the SAME workload ───────
    metrics = {}
    for mt in MODEL_NAMES:
        metrics[mt] = _compute_live_metrics(workload_mv, mt)

    # ── Generate chart data: CPU forecast vs actual ───────────────────────
    WINDOW  = 20
    HORIZON = 5
    cpu_series = workload_mv[:, 0]
    start   = int(len(cpu_series) * 0.2)
    end     = int(len(cpu_series) * 0.8)
    test_ts = list(range(start + WINDOW, end - HORIZON))

    actuals    = [float(cpu_series[t + HORIZON]) for t in test_ts]
    timestamps = test_ts
    forecasts  = {mt: [] for mt in MODEL_NAMES}

    for t in test_ts:
        window = workload_mv[:t + 1]  # multi-resource window
        for mt in MODEL_NAMES:
            if model_is_ready(mt):
                try:
                    result = predict(model_type=mt, window=window)
                    cpu_forecast = result["cpu"]
                    forecasts[mt].append(float(cpu_forecast[-1]))
                except Exception:
                    forecasts[mt].append(None)
            else:
                forecasts[mt].append(None)

    # Sample ≤150 pts for the chart
    N   = len(actuals)
    idx = list(range(0, N, max(1, N // 150)))
    chart = {
        "timestamps": [timestamps[i] for i in idx],
        "actual":     [actuals[i]   for i in idx],
    }
    for mt in MODEL_NAMES:
        chart[mt] = [forecasts[mt][i] for i in idx]

    # Best model by R²
    ready = [mt for mt in metrics if metrics[mt].get("ready")]
    best  = max(ready, key=lambda m: metrics[m].get("r2") or -999) if ready else ""

    # Save to DB
    comp = ModelComparisonResult.objects.create(
        series_length=len(workload_mv), pattern=pattern, seed=seed, best_model=best,
        gbr_rmse=metrics["gbr"].get("rmse"),      gbr_mae=metrics["gbr"].get("mae"),      gbr_r2=metrics["gbr"].get("r2"),
        gbr_accuracy=metrics["gbr"].get("accuracy"),
        lstm_rmse=metrics["lstm"].get("rmse"),     lstm_mae=metrics["lstm"].get("mae"),     lstm_r2=metrics["lstm"].get("r2"),
        lstm_accuracy=metrics["lstm"].get("accuracy"),
        arima_rmse=metrics["arima"].get("rmse"),   arima_mae=metrics["arima"].get("mae"),   arima_r2=metrics["arima"].get("r2"),
        arima_accuracy=metrics["arima"].get("accuracy"),
        combined_rmse=metrics["combined"].get("rmse"), combined_mae=metrics["combined"].get("mae"),
        combined_r2=metrics["combined"].get("r2"),
        combined_accuracy=metrics["combined"].get("accuracy"),
    )

    return {"id": comp.id, "metrics": metrics, "chart": chart, "best_model": best}
