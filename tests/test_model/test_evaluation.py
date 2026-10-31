"""Split, metrics, and statistics helpers."""

import unittest

import numpy as np

from model.data_split import split, split_bounds
from model.experiments import bootstrap_ci, holm, wilcoxon_p
from model.forecast_eval import compute_metrics, forecast_origins


class TestSplit(unittest.TestCase):
    def test_bounds_are_contiguous_and_ordered(self):
        b = split_bounds(5000)
        self.assertEqual(b["train"], (0, 3500))
        self.assertEqual(b["val"], (3500, 4000))
        self.assertEqual(b["test"], (4000, 5000))

    def test_segments_do_not_overlap(self):
        data = np.arange(1000).reshape(-1, 1)
        s = split(data)
        self.assertEqual(sum(len(v) for v in s.values()), 1000)
        self.assertLess(s["train"].max(), s["val"].min())
        self.assertLess(s["val"].max(), s["test"].min())


class TestMetrics(unittest.TestCase):
    def test_origins_keep_targets_inside_segment(self):
        o = forecast_origins(1000, 800, 1000, horizon=5)
        self.assertEqual(o[0], 800)
        self.assertEqual(o[-1] + 5, 1000)

    def test_perfect_forecast(self):
        a = np.random.default_rng(0).uniform(0, 100, (20, 5, 4))
        m = compute_metrics(a, a, baseline_pred=a + 1)
        self.assertEqual(m["mae"], 0.0)
        self.assertEqual(m["accuracy"], 1.0)
        self.assertEqual(m["skill"], 1.0)
        self.assertEqual(m["cpu_r2"], 1.0)

    def test_constant_target_has_no_r2(self):
        a = np.full((10, 5, 4), 3.0)
        self.assertIsNone(compute_metrics(a, a + 1)["cpu_r2"])


class TestStatistics(unittest.TestCase):
    def test_holm_is_monotone_and_capped(self):
        adj = holm({"a": 0.01, "b": 0.04, "c": 0.5, "d": None})
        self.assertAlmostEqual(adj["a"], 0.03)
        self.assertAlmostEqual(adj["b"], 0.08)
        self.assertEqual(adj["c"], 0.5)
        self.assertIsNone(adj["d"])

    def test_wilcoxon_none_for_identical(self):
        self.assertIsNone(wilcoxon_p([1, 2, 3, 4, 5], [1, 2, 3, 4, 5]))

    def test_wilcoxon_detects_shift(self):
        a = np.arange(20, dtype=float)
        self.assertLess(wilcoxon_p(a, a + 1), 0.01)

    def test_bootstrap_ci_contains_mean(self):
        m, lo, hi = bootstrap_ci([1, 2, 3, 4, 5])
        self.assertTrue(lo <= m <= hi)


if __name__ == "__main__":
    unittest.main()
