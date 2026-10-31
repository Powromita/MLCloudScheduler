"""model/evaluate.py — the quick three-scheduler comparison."""

import unittest

from model.evaluate import compare_schedulers


class TestEvaluate(unittest.TestCase):
    def test_compare_schedulers(self):
        res = compare_schedulers(steps=60, seed=0, model_type="persistence")
        for name in ("reactive", "predictive", "oracle"):
            self.assertEqual(res[name]["summary"]["total_steps"], 60)
            self.assertEqual(len(res[name]["records"]), 60)
        self.assertLessEqual(res["oracle"]["summary"]["sla_violations"],
                             res["reactive"]["summary"]["sla_violations"])

    def test_rejects_unknown_pattern(self):
        with self.assertRaises(ValueError):
            compare_schedulers(pattern="spike")


if __name__ == "__main__":
    unittest.main()
