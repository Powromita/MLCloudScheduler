"""
model/train_gbr.py
------------------
Train the multi-output Gradient Boosting forecaster on the training segment
of the primary trace and score it on the test segment.

Usage:
    python model/train_gbr.py

Outputs:
    models/gbr_model.pkl, models/scaler.pkl, models/gbr_meta.json
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.gbr_model import GBRForecaster, build_dataset  # noqa: E402,F401
from model.training import load_primary, print_metrics, score, training_pool  # noqa: E402


def train(verbose: bool = True) -> dict:
    data, bounds = load_primary()
    pool_train, _ = training_pool(data, bounds)
    GBRForecaster().fit(pool_train, verbose=verbose).save()
    metrics = score("gbr", data, bounds)
    if verbose:
        print_metrics("gbr (test)", metrics)
    return metrics


if __name__ == "__main__":
    train()
