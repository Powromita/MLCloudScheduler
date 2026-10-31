import unittest
import os
import numpy as np
from model.train_gbr import build_dataset as build_gbr_dataset
from model.train_lstm import build_training_data as build_lstm_training_data
from model.train_all import train_all


class TestTrainScripts(unittest.TestCase):
    def test_build_gbr_dataset(self):
        # 100 steps x 4 features
        toy_data = np.full((100, 4), 50.0)
        window = 20
        horizon = 5
        X, y = build_gbr_dataset(toy_data, window=window, horizon=horizon)
        # Number of samples = 100 - 20 - 5 + 1 = 76
        self.assertEqual(len(X), 76)
        self.assertEqual(X.shape[1], window * 4)
        self.assertEqual(y.shape[1], horizon * 4)

    def test_build_lstm_training_data(self):
        data = build_lstm_training_data(seed=123)
        self.assertEqual(data.ndim, 2)
        self.assertEqual(data.shape[1], 4)
        self.assertGreater(data.shape[0], 2000)

    def test_train_all_skip_training(self):
        # Set SKIP_TRAINING to verify short-circuiting logic
        os.environ["SKIP_TRAINING"] = "1"
        try:
            result = train_all(verbose=False)
            self.assertEqual(result, {})
        finally:
            os.environ.pop("SKIP_TRAINING", None)


if __name__ == "__main__":
    unittest.main()
