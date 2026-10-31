"""
model/train_lstm.py
-------------------
Train the CNN-BiLSTM-Attention forecaster on the training segment, with early
stopping on the validation segment, then score it on the test segment.

Usage:
    python model/train_lstm.py

Outputs:
    models/lstm_model.pt, models/lstm_scaler.pkl,
    models/lstm_target_scaler.pkl, models/lstm_meta.json
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.lstm_model import LSTMForecaster  # noqa: E402
from model.training import load_primary, print_metrics, score, training_pool  # noqa: E402


def train(verbose: bool = True) -> dict:
    data, bounds = load_primary()
    pool_train, pool_val = training_pool(data, bounds)
    model = LSTMForecaster()
    info = model.fit(pool_train, pool_val, verbose=verbose)
    model.save()
    metrics = score("lstm", data, bounds)
    metrics["training"] = info
    if verbose:
        print_metrics("lstm (test)", metrics)
    return metrics


if __name__ == "__main__":
    train()
