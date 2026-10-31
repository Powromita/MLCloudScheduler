import os
import unittest

from model.train_all import train_all
from model.training import best_model


class TestTrainScripts(unittest.TestCase):
    def test_train_all_skip_training(self):
        os.environ["SKIP_TRAINING"] = "1"
        try:
            self.assertEqual(train_all(verbose=False), {})
        finally:
            os.environ.pop("SKIP_TRAINING", None)

    def test_best_model_uses_validation_only(self):
        summary = {
            "gbr": {"mae": 1.0, "val": {"mae": 3.0}},     # best on test, worse on val
            "lstm": {"mae": 9.0, "val": {"mae": 2.0}},
            "persistence": {"mae": 0.5, "val": {"mae": 0.1}},  # baselines are never selected
        }
        self.assertEqual(best_model(summary), "lstm")


if __name__ == "__main__":
    unittest.main()
