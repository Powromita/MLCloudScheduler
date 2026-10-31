"""NLinear baseline: linear map from the recent window (minus the last value) to the change."""

import tempfile
import unittest

import numpy as np

from model.linear_model import NLinearForecaster


def series(n, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    base = 50 + 10 * np.sin(t / 8)
    return np.clip(np.column_stack([base, base * 0.5, base * 0.2, base * 0.1]) + rng.normal(0, 0.5, (n, 4)), 0, 100)


class TestNLinear(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = series(600)
        cls.model = NLinearForecaster().fit([cls.data[:400], series(400, 1)], verbose=False)

    def test_shapes_and_batch_match(self):
        single = self.model.predict(self.data[:450])
        batch = self.model.predict_batch(self.data, [450])[0]
        self.assertEqual(single.shape, (5, 4))
        np.testing.assert_allclose(single, batch)

    def test_beats_persistence_on_a_smooth_cycle(self):
        origins = np.arange(420, 590)
        actual = np.stack([self.data[t:t + 5] for t in origins])
        pred = self.model.predict_batch(self.data, origins)
        persist = np.repeat(self.data[origins - 1][:, None], 5, axis=1)
        self.assertLess(np.abs(pred - actual).mean(), np.abs(persist - actual).mean())

    def test_constant_history_predicts_constant(self):
        flat = np.full((100, 4), 30.0)
        np.testing.assert_allclose(self.model.predict(flat), 30.0, atol=0.5)

    def test_save_load(self):
        with tempfile.TemporaryDirectory() as d:
            self.model.save(d)
            other = NLinearForecaster()
            self.assertTrue(other.load(d))
            np.testing.assert_allclose(other.predict(self.data[:450]), self.model.predict(self.data[:450]))


if __name__ == "__main__":
    unittest.main()
