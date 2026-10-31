"""Inference services for the ML API."""

import numpy as np


def run_inference(history, model_type: str = "gbr") -> dict:
    """``history`` is a list of CPU values or a list of [cpu, memory, network, disk] rows."""
    from model.inference import model_is_ready, predict

    if not model_is_ready(model_type):
        return {"error": f"Model '{model_type}' not ready. Please train it first."}
    try:
        result = predict(model_type=model_type, window=np.array(history, dtype=float))
    except (FileNotFoundError, RuntimeError, ValueError, OSError) as exc:
        return {"error": str(exc)}
    return {"prediction": result, "model_type": model_type}


def run_inference_all(history) -> dict:
    from model.inference import all_model_statuses, predict_all

    return {"statuses": all_model_statuses(),
            "predictions": predict_all(np.array(history, dtype=float))}
