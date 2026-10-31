import unittest
import numpy as np
from model.evaluate import run_simulation, compare_schedulers
from model.reactive_scheduler import ReactiveScheduler
from model.predictive_scheduler import PredictiveScheduler
from model.metrics_collector import MetricsCollector


class TestEvaluate(unittest.TestCase):
    def setUp(self):
        # Short workload (30 steps x 4 features)
        self.workload_mv = np.full((30, 4), 45.0)

    def test_run_simulation_reactive(self):
        sched = ReactiveScheduler()
        collector = MetricsCollector(scheduler_type="reactive")
        summary = run_simulation(self.workload_mv, sched, collector, "reactive")
        self.assertIsInstance(summary, dict)
        self.assertEqual(summary["total_steps"], 30)
        self.assertEqual(summary["scheduler_type"], "reactive")

    def test_run_simulation_predictive(self):
        sched = PredictiveScheduler(window_size=10, horizon=3)
        collector = MetricsCollector(scheduler_type="predictive")
        summary = run_simulation(self.workload_mv, sched, collector, "predictive")
        self.assertIsInstance(summary, dict)
        self.assertEqual(summary["total_steps"], 30)
        self.assertEqual(summary["scheduler_type"], "predictive")

    def test_compare_schedulers(self):
        result = compare_schedulers(pattern="bitbrains_trace", steps=40, seed=42)
        self.assertEqual(result["pattern"], "bitbrains_trace")
        self.assertEqual(result["steps"], 40)
        self.assertIn("reactive", result)
        self.assertIn("predictive", result)
        self.assertIn("summary", result["reactive"])
        self.assertIn("records", result["reactive"])
        self.assertIn("summary", result["predictive"])
        self.assertIn("records", result["predictive"])

    def test_compare_schedulers_invalid_pattern(self):
        with self.assertRaises(ValueError):
            compare_schedulers(pattern="unknown_pattern", steps=40)


if __name__ == "__main__":
    unittest.main()
