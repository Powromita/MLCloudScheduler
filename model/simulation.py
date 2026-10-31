"""
model/simulation.py
-------------------
Step-by-step scheduling simulation shared by the API and the experiments.

Each step t:
  1. Scale-ups whose provisioning delay has passed become active.
  2. The step is measured: utilisation = demand / (capacity × 10) × 100.
  3. The scheduler observes demand[t] and recommends a capacity.
  4. A larger recommendation is provisioned and becomes active at
     t + 1 + provisioning_delay. A smaller one applies from t + 1.

Rows before ``start`` are a warm-up: the scheduler observes them and makes
decisions (so its history and error statistics are primed), but they are
not measured. Every scheduler starts sized for the last warm-up
demand, so no one is penalised by a cold start.
"""

from __future__ import annotations

import numpy as np

from model.config import CONTEXT_SIZE
from model.metrics_collector import CAPACITY_PER_UNIT, MetricsCollector


def utilisation(demand: np.ndarray, capacity: int) -> np.ndarray:
    """Per-resource utilisation % (uncapped; >100 means unmet demand)."""
    return np.asarray(demand, dtype=float) / max(capacity * CAPACITY_PER_UNIT, 1e-9) * 100.0


def simulate(demand: np.ndarray, scheduler, start: int = 0, end: int | None = None,
             collector: MetricsCollector | None = None, on_step=None) -> MetricsCollector:
    """Run ``scheduler`` over ``demand[start:end]`` and return the collector.

    ``on_step(t, demand_t, capacity)`` is called after each measured step
    (used by the API to log anomalies).
    """
    demand = np.asarray(demand, dtype=float)
    end = len(demand) if end is None else min(end, len(demand))
    collector = collector or MetricsCollector(scheduler_type=scheduler.scheduler_type)
    collector.reset()
    scheduler.reset()

    # Warm-up: the scheduler sees (and reacts to) the recent past, unmeasured.
    for t in range(max(0, start - CONTEXT_SIZE), start):
        scheduler.observe(demand[t])
        scheduler.decide(t)
    capacity = scheduler.units_for(demand[max(start - 1, 0)])
    scheduler.capacity = capacity

    delay = scheduler.provisioning_delay
    pending: list[tuple[int, int]] = []

    for t in range(start, end):
        ready = [target for at, target in pending if at <= t]
        if ready:
            capacity = max([capacity] + ready)
            pending = [(at, target) for at, target in pending if at > t]

        util = utilisation(demand[t], capacity)
        collector.record(
            time_step=t - start,
            workload=float(demand[t, 0]),
            capacity=capacity,
            cpu_usage=min(util[0], 100.0),
            memory_usage=min(util[1], 100.0),
            network_io=min(util[2], 100.0),
            disk_io=min(util[3], 100.0),
            trigger_resource=scheduler.last_trigger,
            sla_violation=bool(np.any(util > 100.0)),
        )
        if on_step is not None:
            on_step(t, demand[t], capacity)

        scheduler.observe(demand[t])
        desired = scheduler.decide(t)
        if desired > capacity:
            if not any(target >= desired for _, target in pending):
                pending.append((t + 1 + delay, desired))
        elif desired < capacity:
            capacity = desired
            pending.clear()
        # keep the scheduler's view of capacity in step with the simulator
        scheduler.capacity = max([capacity] + [tg for _, tg in pending])

    return collector
