"""
model/scheduler_base.py
-----------------------
Shared capacity logic for every scheduler, so the comparison is fair.

Capacity model
  * The cluster runs ``capacity`` identical units (think VM replicas).
  * Each unit serves CAPACITY_PER_UNIT = 10 points of every resource, so
    utilisation_r = demand_r / (capacity × 10) × 100.
  * Demand comes straight from the Bitbrains trace (0–100 per resource).

Sizing rule (identical for all schedulers)
  units = ceil( max_r planned_demand_r / (10 × target_util) )
  clipped to [min_capacity, max_capacity].

Scale-down stabilisation (like the Kubernetes HPA)
  The decision is the *largest* recommendation over the last
  ``scale_down_window`` steps, so capacity only falls after demand has stayed
  low for that long. Scale-ups take effect as soon as they are provisioned.

Subclasses differ only in ``planned_demand`` — what demand they plan for:
  reactive    → the demand observed now
  predictive  → the model's forecast for the steps the decision will cover
  oracle      → the true future demand for those same steps (upper bound)
"""

from __future__ import annotations

import math
from collections import deque

import numpy as np

from model.config import CONTEXT_SIZE, RESOURCE_NAMES
from model.metrics_collector import CAPACITY_PER_UNIT


class BaseScheduler:
    scheduler_type = "base"

    def __init__(self, target_util: float = 0.70, min_capacity: int = 1,
                 max_capacity: int = 30, scale_down_window: int = 6,
                 provisioning_delay: int = 1):
        if not 0 < target_util <= 1:
            raise ValueError("target_util must be in (0, 1].")
        self.target_util = target_util
        self.min_capacity = min_capacity
        self.max_capacity = max_capacity
        self.scale_down_window = scale_down_window
        self.provisioning_delay = provisioning_delay
        self.reset()

    # ── state ────────────────────────────────────────────────────────────────
    def reset(self):
        self.capacity = self.min_capacity
        self._history: list[np.ndarray] = []
        self._recent = deque(maxlen=max(1, self.scale_down_window))
        self._last_trigger = "none"

    @property
    def history(self) -> np.ndarray:
        return np.array(self._history[-CONTEXT_SIZE:], dtype=float)

    @property
    def last_trigger(self) -> str:
        return self._last_trigger

    def observe(self, demand) -> None:
        """Record one step of demand: [cpu, memory, network, disk] on 0–100."""
        self._history.append(np.asarray(demand, dtype=float))
        if len(self._history) > 2 * CONTEXT_SIZE:
            self._history = self._history[-CONTEXT_SIZE:]

    # ── sizing ───────────────────────────────────────────────────────────────
    def units_for(self, demand, target_util: float | None = None) -> int:
        util = target_util or self.target_util
        peak = float(np.max(demand))
        units = math.ceil(peak / (CAPACITY_PER_UNIT * util) - 1e-9) if peak > 0 else 0
        return int(min(max(units, self.min_capacity), self.max_capacity))

    def planned_demand(self, t: int | None) -> tuple[np.ndarray, float]:
        """Return (demand vector to plan for, target utilisation to use)."""
        raise NotImplementedError

    def decide(self, t: int | None = None) -> int:
        """Recommend a capacity after observing step ``t``."""
        if not self._history:
            return self.capacity
        planned, util = self.planned_demand(t)
        desired = self.units_for(planned, util)
        self._recent.append(desired)
        decision = max(self._recent)

        driver = RESOURCE_NAMES[int(np.argmax(planned))]
        if decision > self.capacity:
            self._last_trigger = f"scale_up:{driver}"
        elif decision < self.capacity:
            self._last_trigger = "scale_down"
        else:
            self._last_trigger = "hold"
        if getattr(self, "_anomaly_flag", False):
            self._last_trigger += "+anomaly"
        self.capacity = decision
        return decision
