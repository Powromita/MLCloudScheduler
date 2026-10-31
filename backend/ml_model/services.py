"""Application services for training, inference, and model comparison.

Every metric returned here is computed by ``model/forecast_eval.py`` on the
held-out *test* segment of the trace, so the API, the training summary, and
the offline experiments all agree.
"""

import logging
import os
import sys
from datetime import datetime, timezone

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from .constants import ALL_MODELS, FORECAST_HORIZON, MODEL_NAMES  # noqa: E402
from .inference_service import run_inference, run_inference_all  # noqa: E402,F401
from .models import ModelComparisonResult, ModelTrainingRun  # noqa: E402
from .status_service import get_model_status  # noqa: E402,F401

logger = logging.getLogger(__name__)

HEADLINE = ("rmse", "mae", "r2", "accuracy")


# ── Training ──────────────────────────────────────────────────────────────────
def _save_record(record: ModelTrainingRun, metrics: dict):
    for key in HEADLINE:
        value = metrics.get(key)
        setattr(record, key, float(value) if value is not None else None)
    record.extra_info = {k: v for k, v in metrics.items()
                         if k not in HEADLINE and k != "val"
                         and isinstance(v, (int, float, list, dict, str))}
    record.status = "completed"


def _run_training(model_type: str) -> dict:
    if model_type == "nlinear":
        from model.linear_model import NLinearForecaster
        from model.training import load_primary, score, training_pool
        data, bounds = load_primary()
        pool_train, _ = training_pool(data, bounds)
        NLinearForecaster().fit(pool_train, verbose=False).save()
        return score("nlinear", data, bounds)
    if model_type == "gbr":
        from model.train_gbr import train
        return train(verbose=False)
    if model_type == "lstm":
        from model.train_lstm import train
        return train(verbose=False)
    if model_type == "arima":
        from model.train_arima import train
        return train(verbose=False)
    if model_type == "combined":
        from model.combined_model import CombinedForecaster
        from model.training import load_primary, score, training_pool
        data, bounds = load_primary()
        pool_train, pool_val = training_pool(data, bounds)
        m = CombinedForecaster()   # loads the saved CNN-BiLSTM and GBR components
        info = m.fit(pool_train, pool_val, verbose=False)
        m.save()
        metrics = score("combined", data, bounds)
        metrics["training"] = info
        return metrics
    raise ValueError(f"Unknown model_type: {model_type}")


def trigger_training(model_type: str = "gbr") -> ModelTrainingRun:
    record = ModelTrainingRun.objects.create(model_type=model_type, status="running")
    try:
        _save_record(record, _run_training(model_type))
    except Exception as exc:
        logger.exception("Model training error")
        record.status = "failed"
        record.error_msg = str(exc)[:500]
    finally:
        from model.inference import invalidate_cache
        invalidate_cache(model_type)
    record.finished_at = datetime.now(tz=timezone.utc)
    record.save()
    return record


def trigger_train_all() -> list[ModelTrainingRun]:
    """Run the full pipeline (model/train_all.py) and record one row per model."""
    from model.train_all import train_all
    from model.inference import invalidate_cache

    summary = train_all(verbose=False)
    invalidate_cache()
    records = []
    for mt in MODEL_NAMES:
        record = ModelTrainingRun.objects.create(model_type=mt, status="running")
        metrics = summary.get(mt, {})
        if "error" in metrics or not metrics:
            record.status = "failed"
            record.error_msg = metrics.get("error", "not trained")[:500]
        else:
            _save_record(record, metrics)
        record.finished_at = datetime.now(tz=timezone.utc)
        record.save()
        records.append(record)
    return records


# ── Model comparison on a test-period slice ──────────────────────────────────
def compare_all_models(pattern: str = "bitbrains_trace", steps: int = 300, seed: int = 0) -> dict:
    """Evaluate every model (baselines included) on the same test-period slice.

    ``seed`` is the start offset into the test period. Forecasts read the
    history just before each target, including the steps before the slice.
    """
    from model.forecast_eval import evaluate_segment
    from model.inference import model_is_ready
    from model.workload_generator import test_slice_with_context

    data, warmup = test_slice_with_context(steps=max(steps, 50), offset=seed)
    models = [m for m in ALL_MODELS if model_is_ready(m)]
    metrics, preds = evaluate_segment(data, warmup, len(data), models)
    for mt in ALL_MODELS:
        metrics.setdefault(mt, {"ready": False})
        metrics[mt]["ready"] = mt in models

    # Chart: CPU actual vs each model's 25-minute-ahead forecast
    origins = preds["origins"]
    h = FORECAST_HORIZON - 1
    idx = list(range(0, len(origins), max(1, len(origins) // 150)))
    chart = {
        "horizon_minutes": FORECAST_HORIZON * 5,
        "timestamps": [int(origins[i] - warmup + h) for i in idx],
        "actual": [round(float(preds["actual"][i, h, 0]), 3) for i in idx],
    }
    for mt in ALL_MODELS:
        chart[mt] = ([round(float(preds[mt][i, h, 0]), 3) for i in idx] if mt in preds else [])

    # CNN-BiLSTM upper forecast (P90), when the model provides quantiles.
    if "lstm" in models:
        try:
            from model.inference import predict_batch_quantiles
            q = predict_batch_quantiles("lstm", data, origins)
            if q is not None and "p90" in q:
                chart["lstm_p90"] = [round(float(q["p90"][i, h, 0]), 3) for i in idx]
        except Exception:  # older model without quantiles — omit the band
            logger.debug("lstm_p90 unavailable", exc_info=True)

    learned = [m for m in MODEL_NAMES if m in models]
    best = min(learned, key=lambda m: metrics[m]["mae"]) if learned else ""

    def field(mt, key):
        return metrics.get(mt, {}).get(key)

    comp = ModelComparisonResult.objects.create(
        series_length=len(data) - warmup, pattern=pattern, seed=seed, best_model=best,
        metrics=metrics,
        **{f"{mt}_{k}": field(mt, k) for mt in ("gbr", "lstm", "arima", "combined") for k in ("rmse", "mae", "r2", "accuracy")},
    )
    return {"id": comp.id, "metrics": metrics, "chart": chart, "best_model": best,
            "best_rule": "lowest MAE on this slice", "segment": "test"}
