"""Evaluate Phase 3 forecasting models on a chronological holdout.

This evaluator never shuffles the trace. It uses the final portion of the
Bitbrains trace as a holdout and reports metrics by model, resource, and
forecast horizon. The saved artifacts are evaluated as-is; retraining on the
chronological training split is required before treating the results as a
final leakage-free benchmark.

Usage:
    python scripts/evaluate_phase3.py
    python scripts/evaluate_phase3.py --test-fraction 0.2 --stride 5
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data.bitbrains_loader import load
from model.inference import N_FEATURES, predict

RESOURCE_NAMES = ("cpu", "memory", "network", "disk")
MODEL_NAMES = ("persistence", "moving_average", "gbr", "lstm", "arima", "combined")
WINDOW_SIZE = 20
FORECAST_HORIZON = 5


def _forecast_baseline(window: np.ndarray, model_name: str) -> np.ndarray:
    if model_name == "persistence":
        return np.repeat(window[-1:, :], FORECAST_HORIZON, axis=0)
    if model_name == "moving_average":
        return np.repeat(
            np.mean(window[-5:, :], axis=0, keepdims=True),
            FORECAST_HORIZON,
            axis=0,
        )
    raise ValueError(f"Unsupported baseline: {model_name}")


def _forecast_model(window: np.ndarray, model_name: str) -> np.ndarray:
    result = predict(model_name, window)
    return np.column_stack([result[name] for name in RESOURCE_NAMES])


def _metric_rows(actual: np.ndarray, predicted: np.ndarray, model_name: str) -> list[dict]:
    rows = []
    for horizon in range(FORECAST_HORIZON):
        for resource_index, resource in enumerate(RESOURCE_NAMES):
            y_true = actual[:, horizon, resource_index]
            y_pred = predicted[:, horizon, resource_index]
            rows.append(
                {
                    "model": model_name,
                    "horizon": horizon + 1,
                    "resource": resource,
                    "mae": float(mean_absolute_error(y_true, y_pred)),
                    "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
                    "r2": float(r2_score(y_true, y_pred)),
                    "p95_absolute_error": float(
                        np.percentile(np.abs(y_true - y_pred), 95)
                    ),
                }
            )
    return rows


def evaluate(
    data: np.ndarray,
    test_fraction: float = 0.2,
    stride: int = 5,
    model_names: tuple[str, ...] = MODEL_NAMES,
) -> tuple[list[dict], dict]:
    """Evaluate models on the final chronological portion of ``data``."""
    if data.ndim != 2 or data.shape[1] != N_FEATURES:
        raise ValueError(f"Expected data with shape (steps, {N_FEATURES}), got {data.shape}")
    if not 0 < test_fraction < 1:
        raise ValueError("test_fraction must be between 0 and 1")
    if stride < 1:
        raise ValueError("stride must be at least 1")

    split_index = int(len(data) * (1 - test_fraction))
    first_prediction = max(split_index, WINDOW_SIZE)
    last_prediction = len(data) - FORECAST_HORIZON
    if first_prediction >= last_prediction:
        raise ValueError("The trace is too short for the requested holdout.")

    actual_windows: list[np.ndarray] = []
    predictions: dict[str, list[np.ndarray]] = {name: [] for name in model_names}
    errors: dict[str, str] = {}

    for start in range(first_prediction, last_prediction + 1, stride):
        window = data[start - WINDOW_SIZE : start]
        actual_windows.append(data[start : start + FORECAST_HORIZON])
        for model_name in model_names:
            try:
                if model_name in {"persistence", "moving_average"}:
                    forecast = _forecast_baseline(window, model_name)
                else:
                    forecast = _forecast_model(window, model_name)
                forecast_array = np.asarray(forecast, dtype=float)
                if forecast_array.shape != (FORECAST_HORIZON, N_FEATURES):
                    raise ValueError(
                        f"expected {(FORECAST_HORIZON, N_FEATURES)}, "
                        f"got {forecast_array.shape}"
                    )
                predictions[model_name].append(np.clip(forecast_array, 0, 100))
            except (FileNotFoundError, RuntimeError, ValueError, OSError) as exc:
                errors[model_name] = str(exc)

    actual = np.asarray(actual_windows)
    rows = []
    for model_name, model_predictions in predictions.items():
        if model_name in errors:
            continue
        if len(model_predictions) != len(actual):
            errors[model_name] = "One or more forecasts failed during evaluation."
            continue
        rows.extend(_metric_rows(actual, np.asarray(model_predictions), model_name))

    metadata = {
        "samples": len(data),
        "split_index": split_index,
        "test_fraction": test_fraction,
        "stride": stride,
        "evaluation_windows": len(actual),
        "window_size": WINDOW_SIZE,
        "forecast_horizon": FORECAST_HORIZON,
        "resources": list(RESOURCE_NAMES),
        "errors": errors,
        "warning": (
            "Saved artifacts were evaluated as-is. Retrain using only the "
            "chronological training split before using this as final evidence."
        ),
    }
    return rows, metadata


def _write_results(rows: list[dict], metadata: dict, output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "metrics_by_resource_horizon.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys() if rows else [])
        if rows:
            writer.writeheader()
            writer.writerows(rows)
    (output_dir / "evaluation_metadata.json").write_text(
        json.dumps(metadata, indent=2) + "\n"
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--stride", type=int, default=5)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "outputs" / "phase3",
    )
    args = parser.parse_args()

    rows, metadata = evaluate(load(), args.test_fraction, args.stride)
    _write_results(rows, metadata, args.output_dir)
    print(json.dumps(metadata, indent=2))
    for row in rows:
        print(
            f"{row['model']:16s} h={row['horizon']} "
            f"{row['resource']:8s} MAE={row['mae']:.4f} "
            f"RMSE={row['rmse']:.4f} R2={row['r2']:.4f}"
        )
    print(f"Results written to {args.output_dir}")
    return 0 if not metadata["errors"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
