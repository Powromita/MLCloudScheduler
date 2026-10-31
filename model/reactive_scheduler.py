"""
model/reactive_scheduler.py
----------------------------
Reactive baseline: sizes capacity for the demand it has just observed.

This is how a standard target-tracking autoscaler (Kubernetes HPA, AWS
target tracking) behaves. Because new capacity needs time to start, it is
always one provisioning delay behind a rising load.
"""

from __future__ import annotations

import numpy as np

from model.scheduler_base import BaseScheduler


class ReactiveScheduler(BaseScheduler):
    scheduler_type = "reactive"

    def planned_demand(self, t: int | None):
        return np.asarray(self._history[-1], dtype=float), self.target_util
