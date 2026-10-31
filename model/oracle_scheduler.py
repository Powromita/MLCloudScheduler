"""
model/oracle_scheduler.py
--------------------------
Oracle: the predictive rule with a perfect forecast.

It reads the true future demand for exactly the steps the predictive
scheduler plans for. No real system can do this; it shows the best result
the forecasting approach could reach, so the gap
    reactive → predictive → oracle
says how much of the possible improvement the models capture.
"""

from __future__ import annotations

import numpy as np

from model.config import FORECAST_HORIZON
from model.scheduler_base import BaseScheduler


class OracleScheduler(BaseScheduler):
    scheduler_type = "oracle"

    def __init__(self, demand: np.ndarray, horizon: int = FORECAST_HORIZON, **kwargs):
        self.demand = np.asarray(demand, dtype=float)
        self.horizon = horizon
        super().__init__(**kwargs)

    def planned_demand(self, t: int | None):
        if t is None:
            raise ValueError("The oracle needs the current step index.")
        lo = t + 1 + self.provisioning_delay
        hi = min(t + 1 + self.horizon, len(self.demand))
        if lo >= hi:
            return self.demand[min(t, len(self.demand) - 1)], self.target_util
        return self.demand[lo:hi].max(axis=0), self.target_util
