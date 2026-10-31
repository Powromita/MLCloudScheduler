"""Bitbrains GWA-T-12 workload accessors.

The project deliberately uses one real-world source. Every returned row has
four normalised utilisation channels: CPU, memory, network I/O, and disk I/O.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

RESOURCE_NAMES = ("cpu", "memory", "network", "disk")
PATTERN = "bitbrains_trace"


def generate_from_real_data(steps: int = 600, start_offset: int = 0) -> np.ndarray:
    """Return a contiguous four-resource slice of the processed Bitbrains trace."""
    from data.bitbrains_loader import load

    data = load()
    if data is None or len(data) == 0:
        raise RuntimeError("The Bitbrains trace is unavailable.")
    if data.ndim != 2 or data.shape[1] != len(RESOURCE_NAMES):
        raise ValueError(
            f"Expected a Bitbrains trace with {len(RESOURCE_NAMES)} resources; got {data.shape}."
        )
    steps = min(max(int(steps), 1), len(data))
    start_offset = max(0, min(int(start_offset), len(data) - steps))
    return data[start_offset:start_offset + steps].copy()


def generate_multivariate(pattern: str = PATTERN, steps: int = 600,
                          seed: int = 0) -> np.ndarray:
    """Compatibility entry point; only the Bitbrains trace is supported.

    ``seed`` remains a reproducible start offset for API clients. It does not
    generate random or synthetic workload data.
    """
    if pattern != PATTERN:
        raise ValueError(f"Only '{PATTERN}' is supported; synthetic workloads were removed.")
    return generate_from_real_data(steps=steps, start_offset=seed)


def generate_multivariate_records(pattern: str = PATTERN, steps: int = 600,
                                  seed: int = 0) -> list[dict]:
    """Return Bitbrains rows in the API/chart representation."""
    data = generate_multivariate(pattern=pattern, steps=steps, seed=seed)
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
