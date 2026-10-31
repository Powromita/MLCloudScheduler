"""simulation/services.py"""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import numpy as np
from model.workload_generator import generate_multivariate

from .models import WorkloadRun, WorkloadDataPoint


def generate_and_save(pattern: str, steps: int, seed: int, label: str = "") -> WorkloadRun:
    """Generate multi-resource workload and save to DB."""
    workload_mv = generate_multivariate(pattern=pattern, steps=steps, seed=seed)

    run = WorkloadRun.objects.create(pattern=pattern, steps=steps, seed=seed, label=label)

    datapoints = [
        WorkloadDataPoint(
            run=run,
            time_step=int(t),
            workload=float(workload_mv[t, 0]),
            memory_usage=float(workload_mv[t, 1]),
            network_io=float(workload_mv[t, 2]),
            disk_io=float(workload_mv[t, 3]) if workload_mv.shape[1] > 3 else 0.0,
        )
        for t in range(len(workload_mv))
    ]
    WorkloadDataPoint.objects.bulk_create(datapoints)
    return run
