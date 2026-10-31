"""
model/evaluate.py
-----------------
Runs both schedulers on Bitbrains trace slices and returns structured results.
"""

import sys
import os
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from model.workload_generator import generate_multivariate, PATTERN
from model.reactive_scheduler   import ReactiveScheduler
from model.predictive_scheduler import PredictiveScheduler
from model.metrics_collector    import MetricsCollector, CAPACITY_PER_UNIT


def run_simulation(workload_mv: np.ndarray, scheduler, collector: MetricsCollector,
                   scheduler_type: str) -> dict:
    """
    Step through a multi-resource workload, collect metrics, return summary.

    Parameters
    ----------
    workload_mv : np.ndarray
        Shape (steps, 4) — [cpu_usage, memory_usage, network_io, disk_io].
    """
    scheduler.reset()
    collector.reset()

    for t in range(len(workload_mv)):
        cpu_raw = float(workload_mv[t, 0])
        mem_raw = float(workload_mv[t, 1])
        net_raw = float(workload_mv[t, 2])
        disk_raw = float(workload_mv[t, 3])

        cap_units = max(scheduler.capacity * CAPACITY_PER_UNIT, 1)
        cpu_pct = min(cpu_raw / cap_units * 100.0, 100.0)
        mem_pct = min(mem_raw / cap_units * 100.0, 100.0)
        net_pct = min(net_raw / cap_units * 100.0, 100.0)
        disk_pct = min(disk_raw / cap_units * 100.0, 100.0)

        if scheduler_type == "reactive":
            capacity = scheduler.decide(cpu_raw, cpu_pct, mem_pct, net_pct, disk_pct)
        else:
            scheduler.observe(cpu_raw, cpu_pct, mem_pct, net_pct, disk_pct)
            capacity = scheduler.decide()
        trigger = scheduler.last_trigger

        collector.record(
            time_step=t,
            workload=cpu_raw,
            capacity=capacity,
            cpu_usage=cpu_pct,
            memory_usage=mem_pct,
            network_io=net_pct,
            disk_io=disk_pct,
            trigger_resource=trigger,
        )

    return collector.summary()


def compare_schedulers(pattern: str = PATTERN, steps: int = 200,
                       seed: int = 42) -> dict:
    """
    Run reactive and predictive schedulers on the same multi-resource workload.
    """
    if pattern != PATTERN:
        raise ValueError(f"Only '{PATTERN}' is supported")
    workload_mv = generate_multivariate(pattern=PATTERN, steps=steps, seed=seed)

    reactive_sched   = ReactiveScheduler()
    predictive_sched = PredictiveScheduler(window_size=20, horizon=5)

    r_collector = MetricsCollector(scheduler_type="reactive")
    p_collector = MetricsCollector(scheduler_type="predictive")

    r_summary = run_simulation(workload_mv, reactive_sched,   r_collector,   "reactive")
    p_summary = run_simulation(workload_mv, predictive_sched, p_collector, "predictive")

    r_df = r_collector.to_dataframe()
    p_df = p_collector.to_dataframe()

    def df_to_records(df):
        return df.to_dict(orient="records")

    return {
        "pattern":    pattern,
        "steps":      steps,
        "seed":       seed,
        "reactive": {
            "summary": r_summary,
            "records": df_to_records(r_df),
        },
        "predictive": {
            "summary": p_summary,
            "records": df_to_records(p_df),
        },
    }


if __name__ == "__main__":
    result = compare_schedulers()
    print(result["reactive"]["summary"])
    print(result["predictive"]["summary"])
