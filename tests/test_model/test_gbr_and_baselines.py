"""GBR (residual formulation) and the naive baselines."""

import tempfile
import unittest

import numpy as np

from model.baselines import MovingAverageForecaster, PersistenceForecaster
from model.gbr_model import GBRForecaster, build_dataset, window_features


class TestBaselines(unittest.TestCase):
    def setUp(self):
        self.data = np.arange(40 * 4, dtype=float).reshape(40, 4)

    def test_persistence(self):
        np.testing.assert_allclose(PersistenceForecaster().predict(self.data[:10]),
                                   np.repeat(self.data[9:10], 5, axis=0))

    def test_moving_average(self):
        np.testing.assert_allclose(MovingAverageForecaster(window=3).predict(self.data[:10])[0],
                                   self.data[7:10].mean(axis=0))

    def test_batch_matches_single(self):
        for f in (PersistenceForecaster(), MovingAverageForecaster()):
            batch = f.predict_batch(self.data, [10, 25])
            np.testing.assert_allclose(batch[1], f.predict(self.data[:25]))


class TestGBR(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(0)
        t = np.arange(300)
        base = 50 + 10 * np.sin(t / 10)
        cls.data = np.clip(np.column_stack([base] * 4) + rng.normal(0, 1, (300, 4)), 0, 100)
        cls.model = GBRForecaster(n_estimators=20).fit(cls.data[:240], verbose=False)

    def test_build_dataset_shapes(self):
        X, y = build_dataset(np.full((100, 4), 50.0), window=20, horizon=5)
        self.assertEqual(X.shape, (76, 80))
        self.assertEqual(y.shape, (76, 20))

    def test_window_features_length(self):
        self.assertEqual(len(window_features(self.data[:20])), 20 * 4 + 12)

    def test_predict_and_batch(self):
        single = self.model.predict(self.data[:260])
        batch = self.model.predict_batch(self.data, [260])[0]
        self.assertEqual(single.shape, (5, 4))
        np.testing.assert_allclose(single, batch)

    def test_save_load(self):
        with tempfile.TemporaryDirectory() as d:
            self.model.save(d)
            other = GBRForecaster()
            self.assertTrue(other.load(d))
            np.testing.assert_allclose(other.predict(self.data[:250]), self.model.predict(self.data[:250]))


if __name__ == "__main__":
    unittest.main()
