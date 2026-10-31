"""Schedulers: shared sizing rule, stabilisation, forecasts, margin, oracle."""

import unittest

import numpy as np

from model.oracle_scheduler import OracleScheduler
from model.predictive_scheduler import MARGIN_MIN_SAMPLES, PredictiveScheduler
from model.reactive_scheduler import ReactiveScheduler


def row(cpu, mem=0.0, net=0.0, disk=0.0):
    return np.array([cpu, mem, net, disk], dtype=float)


class TestSizingRule(unittest.TestCase):
    def test_units_for_uses_peak_resource_and_target(self):
        s = ReactiveScheduler(target_util=0.5)
        # 40 points of memory at 50% target with 10 points/unit → 8 units
        self.assertEqual(s.units_for(row(10, 40)), 8)

    def test_units_clipped_to_limits(self):
        s = ReactiveScheduler(min_capacity=2, max_capacity=5)
        self.assertEqual(s.units_for(row(0)), 2)
        self.assertEqual(s.units_for(row(100)), 5)

    def test_invalid_target(self):
        with self.assertRaises(ValueError):
            ReactiveScheduler(target_util=1.5)


class TestReactive(unittest.TestCase):
    def test_scales_up_immediately(self):
        s = ReactiveScheduler(target_util=0.7)
        s.observe(row(70))
        self.assertEqual(s.decide(), 10)
        self.assertTrue(s.last_trigger.startswith("scale_up"))

    def test_scale_down_waits_for_stabilisation_window(self):
        s = ReactiveScheduler(target_util=0.7, scale_down_window=3)
        s.observe(row(70)); s.decide()          # 10 units
        decisions = []
        for _ in range(3):
            s.observe(row(7)); decisions.append(s.decide())
        self.assertEqual(decisions[:2], [10, 10])   # still inside the window
        self.assertEqual(decisions[2], 1)            # window passed → scale down

    def test_reset(self):
        s = ReactiveScheduler()
        s.observe(row(90)); s.decide()
        s.reset()
        self.assertEqual(s.capacity, s.min_capacity)
        self.assertEqual(len(s.history), 0)


class TestPredictive(unittest.TestCase):
    def test_plans_for_forecast_peak_after_delay(self):
        forecast = np.array([row(10), row(70), row(35), row(20), row(14)])
        s = PredictiveScheduler(forecast_fn=lambda h, t: forecast, target_util=0.7,
                                provisioning_delay=1)
        s.observe(row(10))
        # forecast[0] is ignored (decision can't take effect in time) → peak 70
        self.assertEqual(s.decide(0), 10)

    def test_persistence_forecast_equals_reactive(self):
        rng = np.random.default_rng(0)
        demand = rng.uniform(0, 100, size=(50, 4))
        r = ReactiveScheduler()
        p = PredictiveScheduler(forecast_fn=lambda h, t: np.repeat(h[-1:], 5, axis=0))
        for t, d in enumerate(demand):
            r.observe(d); p.observe(d)
            self.assertEqual(r.decide(t), p.decide(t))

    def test_falls_back_to_reactive_without_model(self):
        def missing(_h, _t):
            raise FileNotFoundError
        s = PredictiveScheduler(forecast_fn=missing, target_util=0.7)
        s.observe(row(70))
        self.assertEqual(s.decide(), 10)

    def test_margin_learns_from_under_predictions(self):
        # Forecast is always 10 points too low; once enough errors are seen the
        # margin should add ~10 points to every horizon.
        s = PredictiveScheduler(forecast_fn=lambda h, t: np.tile(row(40), (5, 1)),
                                margin_quantile=0.9)
        for t in range(MARGIN_MIN_SAMPLES + 10):
            s.observe(row(50)); s.decide(t)
        np.testing.assert_allclose(s.current_margin()[:, 0], 10.0)
        np.testing.assert_allclose(s.current_margin()[:, 1:], 0.0)

    def test_no_margin_before_enough_samples(self):
        s = PredictiveScheduler(forecast_fn=lambda h, t: np.zeros((5, 4)), margin_quantile=0.9)
        s.observe(row(50)); s.decide(0)
        self.assertTrue(np.all(s.current_margin() == 0))

    def test_anomaly_headroom_lowers_target(self):
        class AlwaysAnomalous:
            def reset(self): pass
            def detect(self, _obs): return True
        base = PredictiveScheduler(forecast_fn=lambda h, t: np.repeat(h[-1:], 5, axis=0),
                                   target_util=0.7)
        headroom = PredictiveScheduler(forecast_fn=lambda h, t: np.repeat(h[-1:], 5, axis=0),
                                       target_util=0.7, anomaly_detector=AlwaysAnomalous(),
                                       anomaly_headroom=0.2)
        for s in (base, headroom):
            s.observe(row(70))
        self.assertGreater(headroom.decide(), base.decide())
        self.assertIn("anomaly", headroom.last_trigger)


class TestOracle(unittest.TestCase):
    def test_reads_true_future_window(self):
        demand = np.array([row(10)] * 3 + [row(70)] + [row(10)] * 6)
        s = OracleScheduler(demand, target_util=0.7, provisioning_delay=1)
        s.observe(demand[0])
        # decision at t=0 covers steps 2..5, which include the 70 at t=3
        self.assertEqual(s.decide(0), 10)

    def test_requires_time_index(self):
        s = OracleScheduler(np.zeros((5, 4)))
        s.observe(row(1))
        with self.assertRaises(ValueError):
            s.decide(None)


if __name__ == "__main__":
    unittest.main()
