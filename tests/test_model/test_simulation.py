"""Simulator: delays, measurement, warm-up."""

import unittest

import numpy as np

from model.oracle_scheduler import OracleScheduler
from model.reactive_scheduler import ReactiveScheduler
from model.simulation import simulate, utilisation


def flat(cpu, n):
    return np.tile([cpu, 0.0, 0.0, 0.0], (n, 1))


class TestSimulation(unittest.TestCase):
    def test_utilisation(self):
        np.testing.assert_allclose(utilisation([50, 10, 0, 0], 10), [50, 10, 0, 0])

    def test_measures_only_after_start(self):
        demand = flat(30, 100)
        c = simulate(demand, ReactiveScheduler(), start=40, end=90)
        self.assertEqual(c.summary()["total_steps"], 50)

    def test_step_increase_causes_unmet_demand_for_reactive_but_not_oracle(self):
        demand = np.vstack([flat(20, 50), flat(90, 50)])
        r = simulate(demand, ReactiveScheduler(provisioning_delay=2), start=10).summary()
        o = simulate(demand, OracleScheduler(demand, provisioning_delay=2), start=10).summary()
        # Reactive sees the jump at t=50 and gets capacity at t=53 → 3 unmet steps
        self.assertEqual(r["sla_violations"], 3)
        self.assertEqual(o["sla_violations"], 0)

    def test_longer_delay_hurts_reactive_more(self):
        demand = np.vstack([flat(20, 30), flat(90, 30)] * 3)
        short = simulate(demand, ReactiveScheduler(provisioning_delay=1), start=10).summary()
        long = simulate(demand, ReactiveScheduler(provisioning_delay=3), start=10).summary()
        self.assertGreater(long["sla_violations"], short["sla_violations"])

    def test_starts_sized_for_last_warmup_demand(self):
        demand = flat(70, 100)
        c = simulate(demand, ReactiveScheduler(target_util=0.7), start=50)
        self.assertEqual(c.to_dataframe()["capacity"].iloc[0], 10)
        self.assertEqual(c.summary()["sla_violations"], 0)


if __name__ == "__main__":
    unittest.main()
