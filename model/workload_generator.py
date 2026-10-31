"""Bitbrains GWA-T-12 workload accessors.

The project uses one real-world source. Every returned row has four
normalised utilisation channels on a 0–100 scale: CPU, memory, network I/O,
and disk I/O. Nothing here is synthetic.

``seed`` is kept as the public parameter name for API compatibility, but it
is a *start offset* (in 5-minute steps), not a random seed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from model.config import CONTEXT_SIZE, RESOURCE_NAMES
from model.data_split import split_bounds

PATTERN = "bitbrains_trace"


def _load_trace() -> np.ndarray:
    from data.bitbrains_loader import load

    data = load()
    if data is None or len(data) == 0:
        raise RuntimeError("The Bitbrains trace is unavailable.")
    if data.ndim != 2 or data.shape[1] != len(RESOURCE_NAMES):
        raise ValueError(
            f"Expected a Bitbrains trace with {len(RESOURCE_NAMES)} resources; got {data.shape}."
        )
    return data


def generate_from_real_data(steps: int = 600, start_offset: int = 0,
                            segment: str | None = None) -> np.ndarray:
    """Return a contiguous slice of the trace.

    With ``segment`` set ("train", "val" or "test") the slice is taken from
    inside that segment and ``start_offset`` is relative to its start.
    """
    data = _load_trace()
    lo, hi = (0, len(data)) if segment is None else split_bounds(len(data))[segment]
    length = hi - lo
    steps = min(max(int(steps), 1), length)
    start = lo + max(0, min(int(start_offset), length - steps))
    return data[start:start + steps].copy()


def generate_multivariate(pattern: str = PATTERN, steps: int = 600,
                          seed: int = 0, segment: str | None = None) -> np.ndarray:
    """Return a Bitbrains slice; ``seed`` is the start offset in steps."""
    if pattern != PATTERN:
        raise ValueError(f"Only '{PATTERN}' is supported; synthetic workloads were removed.")
    return generate_from_real_data(steps=steps, start_offset=seed, segment=segment)


def test_slice_with_context(steps: int, offset: int = 0,
                            context: int = CONTEXT_SIZE) -> tuple[np.ndarray, int]:
    """Return ``(array, warmup)`` for experiments run on the held-out test period.

    ``array[:warmup]`` is the history immediately before the slice (used only
    as model input); ``array[warmup:]`` is the evaluated test slice.
    """
    data = _load_trace()
    lo, hi = split_bounds(len(data))["test"]
    steps = min(max(int(steps), 1), hi - lo)
    start = lo + max(0, min(int(offset), hi - lo - steps))
    begin = max(0, start - context)
    return data[begin:start + steps].copy(), start - begin


def generate_multivariate_records(pattern: str = PATTERN, steps: int = 600,
                                  seed: int = 0, segment: str | None = None) -> list[dict]:
    """Return Bitbrains rows in the API/chart representation."""
    data = generate_multivariate(pattern=pattern, steps=steps, seed=seed, segment=segment)
    return [
        {
            "timestamp": t,
            "cpu_usage": round(float(row[0]), 4),
            "memory_usage": round(float(row[1]), 4),
            "network_io": round(float(row[2]), 4),
            "disk_io": round(float(row[3]), 4),
            "workload": round(float(row[0]), 4),
        }
        for t, row in enumerate(data)
    ]


def to_dataframe(workload: np.ndarray, pattern_name: str = PATTERN) -> pd.DataFrame:
    """Convert a four-resource Bitbrains slice to a labelled data frame."""
    if workload.ndim != 2 or workload.shape[1] != len(RESOURCE_NAMES):
        raise ValueError("Expected a (steps, 4) Bitbrains workload array.")
    return pd.DataFrame({
        "time_step": np.arange(len(workload)),
        "cpu_usage": workload[:, 0].round(4),
        "memory_usage": workload[:, 1].round(4),
        "network_io": workload[:, 2].round(4),
        "disk_io": workload[:, 3].round(4),
        "pattern": pattern_name,
    })
