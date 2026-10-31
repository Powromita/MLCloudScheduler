"""
model/train_arima.py
---------------------
Select and fit per-resource ARIMA orders on the training segment, then score
on the test segment with parameters held fixed.

Usage:
    python model/train_arima.py

Outputs:
    models/arima_meta.json   (orders + fitted parameters per resource)
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.arima_model import ARIMAForecaster  # noqa: E402
from model.training import load_primary, print_metrics, score, train_val  # noqa: E402


def train(verbose: bool = True) -> dict:
    data, bounds = load_primary()
    train_data, _ = train_val(data, bounds)
    model = ARIMAForecaster()
    info = model.fit(train_data, verbose=verbose)
    model.save()
    metrics = score("arima", data, bounds)
    metrics["training"] = info
    if verbose:
        print_metrics("arima (test)", metrics)
    return metrics


if __name__ == "__main__":
    train()
