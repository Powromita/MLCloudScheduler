"""
model/data_split.py
-------------------
Chronological train / validation / test split.

The trace is never shuffled. Forecast windows whose *targets* fall in the
test segment may read history from earlier segments (that is the past, so it
is legitimate input), but no model parameter, scaler, or ensemble weight is
ever fitted on test targets.
"""

from __future__ import annotations

import numpy as np

from model.config import TRAIN_FRACTION, VAL_FRACTION

SEGMENTS = ("train", "val", "test")


def split_bounds(n_steps: int) -> dict[str, tuple[int, int]]:
    """Return ``{segment: (start, end)}`` index ranges for a trace of ``n_steps``."""
    # round() avoids float artefacts (0.7 + 0.1 = 0.7999…) moving a boundary.
    train_end = int(round(n_steps * TRAIN_FRACTION))
    val_end = int(round(n_steps * (TRAIN_FRACTION + VAL_FRACTION)))
    return {
        "train": (0, train_end),
        "val": (train_end, val_end),
        "test": (val_end, n_steps),
    }


def segment(data: np.ndarray, name: str) -> np.ndarray:
    """Return one segment of ``data`` as a copy."""
    if name not in SEGMENTS:
        raise ValueError(f"Unknown segment '{name}'. Use one of {SEGMENTS}.")
    start, end = split_bounds(len(data))[name]
    return data[start:end].copy()


def split(data: np.ndarray) -> dict[str, np.ndarray]:
    """Return all three segments."""
    return {name: segment(data, name) for name in SEGMENTS}
