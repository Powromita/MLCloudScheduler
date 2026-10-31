"""
model/evaluate.py
-----------------
Quick command-line comparison of the reactive, predictive and oracle
schedulers on a slice of the held-out test period.

    python model/evaluate.py

For the full multi-VM study use ``scripts/run_experiments.py``.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.oracle_scheduler import OracleScheduler  # noqa: E402
from model.predictive_scheduler import PredictiveScheduler  # noqa: E402
from model.reactive_scheduler import ReactiveScheduler  # noqa: E402
from model.simulation import simulate  # noqa: E402
from model.workload_generator import PATTERN, test_slice_with_context  # noqa: E402


def compare_schedulers(pattern: str = PATTERN, steps: int = 200, seed: int = 0,
                       target_util: float = 0.7, model_type: str | None = None,
                       use_margin: bool = True) -> dict:
    """Run all three schedulers on the same test-period slice (``seed`` = start offset)."""
    if pattern != PATTERN:
        raise ValueError(f"Only '{PATTERN}' is supported")
    from model.training import selected_model

    data, warmup = test_slice_with_context(steps=steps, offset=seed)
    model_type = model_type or selected_model()
    schedulers = {
        "reactive": ReactiveScheduler(target_util=target_util),
        "predictive": PredictiveScheduler(model_type=model_type, target_util=target_util,
                                          margin_quantile=0.9 if use_margin else None),
        "oracle": OracleScheduler(data, target_util=target_util),
    }
    out = {"pattern": pattern, "steps": len(data) - warmup, "seed": seed,
           "target_util": target_util, "forecast_model": model_type}
    for name, sch in schedulers.items():
        collector = simulate(data, sch, start=warmup)
        out[name] = {"summary": collector.summary(),
                     "records": collector.to_dataframe().to_dict(orient="records")}
    return out


if __name__ == "__main__":
    result = compare_schedulers()
    for name in ("reactive", "predictive", "oracle"):
        s = result[name]["summary"]
        print(f"{name:10s} unmet {s['sla_violation_rate']:5.2f}%  overload {s['overload_rate']:5.2f}%  "
              f"avg capacity {s['avg_capacity']:.2f}")
