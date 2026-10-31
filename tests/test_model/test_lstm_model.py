"""CNN-BiLSTM forecaster: features, RevIN, quantile head, multi-VM fitting, persistence."""

import tempfile
import unittest

import numpy as np

import model.lstm_model as lstm_mod
from model.lstm_model import LSTMForecaster, _block_features, engineer_features


def series(n, level=50.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    base = level + 10 * np.sin(t / 15)
    return np.clip(np.column_stack([base, base * 0.5, base * 0.1, base * 0.05])
                   + rng.normal(0, 1, (n, 4)), 0, 100)


class TestFeatures(unittest.TestCase):
    def test_features_are_causal(self):
        d = series(120)
        full = engineer_features(d)
        part = engineer_features(d[:80])
        np.testing.assert_allclose(full[:len(part)], part, rtol=1e-5)

    def test_feature_width(self):
        self.assertEqual(engineer_features(series(60)).shape[1], lstm_mod.N_ENG_FEATURES)

    def test_raw_only_features(self):
        out = _block_features(series(60)[None], use_features=False)
        self.assertEqual(out.shape[-1], 4)


class TestLSTM(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls._epochs = lstm_mod.EPOCHS
        lstm_mod.EPOCHS = 2
        cls.a, cls.b = series(400, 60, 1), series(400, 10, 2)
        cls.model = LSTMForecaster()
        cls.info = cls.model.fit([cls.a[:300], cls.b[:300]], [cls.a[300:], cls.b[300:]], verbose=False)

    @classmethod
    def tearDownClass(cls):
        lstm_mod.EPOCHS = cls._epochs

    def test_training_info_has_history(self):
        self.assertEqual(self.info["train_vms"], 2)
        self.assertEqual(len(self.info["history"]), 2)
        self.assertIn("val_loss", self.info["history"][0])
        self.assertGreaterEqual(self.info["best_epoch"], 1)

    def test_predict_shape_and_range(self):
        pred = self.model.predict(self.a[:200])
        self.assertEqual(pred.shape, (5, 4))
        self.assertTrue(np.all((pred >= 0) & (pred <= 100)))

    def test_p90_never_below_p50(self):
        q = self.model.predict_batch_quantiles(self.a, np.arange(100, 300, 20))
        self.assertTrue(np.all(q["p90"] >= q["p50"] - 1e-6))

    def test_batch_matches_single(self):
        origins = np.array([150, 220, 330])
        batch = self.model.predict_batch(self.a, origins)
        for i, t in enumerate(origins):
            np.testing.assert_allclose(batch[i], self.model.predict(self.a[:t]), atol=1e-3)

    def test_revin_shift_equivariance(self):
        # With per-window normalisation, shifting the history by a constant shifts
        # the forecast by the same constant (away from the 0/100 clip limits).
        h = self.a[100:200]
        np.testing.assert_allclose(self.model.predict(h + 5.0), self.model.predict(h) + 5.0, atol=1e-3)

    def test_short_history_is_padded(self):
        self.assertEqual(self.model.predict(self.a[:10]).shape, (5, 4))

    def test_save_and_load(self):
        with tempfile.TemporaryDirectory() as d:
            self.model.save(d)
            other = LSTMForecaster()
            self.assertTrue(other.load(d))
            np.testing.assert_allclose(other.predict(self.a[:200]), self.model.predict(self.a[:200]), atol=1e-4)

    def test_ablation_variant_trains(self):
        m = LSTMForecaster(use_cnn=False, use_attention=False, use_features=False, revin=False)
        m.fit(self.a[:300], self.a[300:], verbose=False)
        self.assertEqual(m.predict(self.a[:200]).shape, (5, 4))

    def test_explain_returns_attention(self):
        e = self.model.explain(self.a[:200])
        self.assertAlmostEqual(sum(e["attention"]), 1.0, places=4)
        self.assertEqual(len(e["attention"]) * e["attention_step_span"], self.model.window)
        self.assertEqual(len(e["history"]["cpu"]), self.model.window)
        self.assertEqual(len(e["p90"]["cpu"]), 5)

    def test_seed_ensemble_members(self):
        self.assertEqual(len(self.model._members), self.model.n_seeds)
        self.assertEqual(len(self.info["members"]), self.model.n_seeds)
        with tempfile.TemporaryDirectory() as d:
            self.model.save(d)
            other = LSTMForecaster()
            other.load(d)
            self.assertEqual(other.n_seeds, self.model.n_seeds)

    def test_untrained_raises(self):
        with self.assertRaises(RuntimeError):
            LSTMForecaster().predict(self.a[:100])


if __name__ == "__main__":
    unittest.main()
