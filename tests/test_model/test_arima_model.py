"""ARIMA forecaster: order selection on training data, fixed parameters at forecast time."""

import tempfile
import unittest

import numpy as np

from model.arima_model import ARIMAForecaster


def ar_series(n, seed=1):
    rng = np.random.default_rng(seed)
    x = np.zeros((n, 4))
    for t in range(1, n):
        x[t] = 0.8 * x[t - 1] + rng.normal(0, 1, 4)
    return np.clip(50 + 5 * x, 0, 100)


class TestARIMA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = ar_series(260)
        cls.model = ARIMAForecaster()
        cls.info = cls.model.fit(cls.data[:200], verbose=False)

    def test_orders_and_params_stored(self):
        self.assertEqual(set(self.info), {"cpu", "memory", "network", "disk"})
        self.assertTrue(all(p is not None for p in self.model._params))

    def test_predict_shape(self):
        pred = self.model.predict(self.data[:220])
        self.assertEqual(pred.shape, (5, 4))
        self.assertTrue(np.all((pred >= 0) & (pred <= 100)))

    def test_batch_matches_single(self):
        batch = self.model.predict_batch(self.data, [210, 240])
        np.testing.assert_allclose(batch[1], self.model.predict(self.data[:240]))

    def test_save_load_round_trip(self):
        with tempfile.TemporaryDirectory() as d:
            self.model.save(d)
            other = ARIMAForecaster()
            self.assertTrue(other.load(d))
            np.testing.assert_allclose(other.predict(self.data[:230]), self.model.predict(self.data[:230]))

    def test_untrained_raises(self):
        with self.assertRaises(RuntimeError):
            ARIMAForecaster().predict(self.data[:50])


if __name__ == "__main__":
    unittest.main()
