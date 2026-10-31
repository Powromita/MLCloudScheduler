"""Model readiness plus the test-segment metrics saved by training."""

import json
import logging
import os

from .constants import ALL_MODELS
from .models import ModelTrainingRun

logger = logging.getLogger(__name__)
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
SUMMARY_PATH = os.path.join(_PROJECT_ROOT, "models", "training_summary.json")


def _load_summary() -> dict:
    if not os.path.exists(SUMMARY_PATH):
        return {}
    try:
        with open(SUMMARY_PATH, encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        logger.exception("Failed to load training summary")
        return {}


def get_model_status() -> dict:
    """Readiness and latest metrics for every model (baselines included).

    Metrics come from models/training_summary.json (written by train_all.py)
    because it scores every model on the same test windows. A newer single-
    model training run from the API overrides it for that model.
    """
    from model.inference import all_model_statuses

    from datetime import datetime, timezone

    statuses = all_model_statuses()
    saved = _load_summary()
    result = {"statuses": statuses, "meta": saved.get("meta", {})}
    summary_time = (datetime.fromtimestamp(os.path.getmtime(SUMMARY_PATH), tz=timezone.utc)
                    if os.path.exists(SUMMARY_PATH) else None)

    for mt in ALL_MODELS:
        metrics = dict(saved.get(mt, {})) if isinstance(saved.get(mt), dict) else {}
        latest = ModelTrainingRun.objects.filter(model_type=mt, status="completed").first()
        finished = None
        newer = (latest is not None and latest.finished_at is not None
                 and (summary_time is None or latest.finished_at > summary_time))
        if newer and latest.mae is not None:
            metrics.update({"rmse": latest.rmse, "mae": latest.mae, "r2": latest.r2,
                            "accuracy": latest.accuracy, **(latest.extra_info or {})})
            finished = latest.finished_at.isoformat() if latest.finished_at else None
        result[mt] = {
            "ready": statuses.get(mt, False),
            "baseline": mt in ("persistence", "moving_average"),
            "r2": metrics.get("r2"),
            "rmse": metrics.get("rmse"),
            "mae": metrics.get("mae"),
            "accuracy": metrics.get("accuracy"),
            "skill": metrics.get("skill"),
            "extra_info": {k: v for k, v in metrics.items() if k not in ("val",)},
            "finished_at": finished,
        }
    return result
