"""
tests/test_model/test_lstm_model.py
------------------------------------
Unit tests for the CNN + BiLSTM + Temporal Attention forecaster.
"""
import unittest
import tempfile

import numpy as np
import torch

from model.lstm_model import (
    LSTMForecaster,
    engineer_features,
    get_lstm,
    WINDOW_SIZE,
    FORECAST_HORIZON,
    N_FEATURES,
    N_ENG_FEATURES,
)


class TestEngineerFeatures(unittest.TestCase):
    """Tests for the feature-engineering helper."""

    def test_output_shape(self):
        """Engineered matrix has correct column count and drops leading NaN rows."""
        data = np.random.default_rng(0).uniform(0, 100, (80, 4)).astype(np.float32)
        eng = engineer_features(data, n_lag=5, roll_win=5)
        # rolling_std uses fillna(0.0), so only the n_lag shifts cause NaN → 5 rows dropped
        expected_rows = 80 - 5
        self.assertEqual(eng.shape[0], expected_rows)
        # Columns: 4 channels × (1 + 5 lags + 2 rolling) = 32
        self.assertEqual(eng.shape[1], 32)

    def test_log1p_applied(self):
        """Raw channel values should be log1p-transformed (first 4 cols)."""
        data = np.ones((20, 4), dtype=np.float32) * 10.0
        eng = engineer_features(data, n_lag=5, roll_win=5)
        # First 4 columns are log1p of the raw channels
        expected_log = np.log1p(10.0)
        np.testing.assert_allclose(eng[:, 0], expected_log, rtol=1e-5)

    def test_no_nan_in_output(self):
        """No NaN values should remain after feature engineering."""
        data = np.random.default_rng(7).uniform(0, 100, (60, 4)).astype(np.float32)
        eng = engineer_features(data, n_lag=5, roll_win=5)
        self.assertFalse(np.isnan(eng).any())


class TestLSTMForecaster(unittest.TestCase):
    """Tests for the LSTMForecaster wrapper."""

    def setUp(self):
        # Small config for speed: window=15, hidden=16, horizon=3
        self.forecaster = LSTMForecaster(
            window=15,
            hidden=16,
            n_features=4,
            forecast_horizon=3,
        )
        rng = np.random.default_rng(42)
        self.toy_data = rng.uniform(20.0, 80.0, size=(80, 4)).astype(np.float32)

    def test_init_not_ready(self):
        self.assertFalse(self.forecaster.is_ready())
        self.assertEqual(self.forecaster.window, 15)
        self.assertEqual(self.forecaster.forecast_horizon, 3)

    def test_build_model_returns_module(self):
        model = self.forecaster._build_model()
        self.assertIsInstance(model, torch.nn.Module)

    def test_build_model_forward_pass(self):
        """Model should accept (batch, window, n_eng_features) input."""
        model = self.forecaster._build_model()
        n_eng = self.forecaster._n_eng  # 3 × (1+5+2) = 24
        dummy = torch.zeros((2, 15, n_eng), dtype=torch.float32)
        out = model(dummy)
        self.assertEqual(out.shape, (2, 3 * 4))  # batch × (horizon × n_features)

    def test_build_dataset_shapes(self):
        """Sliding-window dataset builder returns correct shapes."""
        from sklearn.preprocessing import StandardScaler, MinMaxScaler
        eng = engineer_features(self.toy_data)
        raw_aligned = self.toy_data[len(self.toy_data) - len(eng):]

        scaler = StandardScaler()
        eng_scaled = scaler.fit_transform(eng)

        tscaler = MinMaxScaler()
        target_scaled = tscaler.fit_transform(raw_aligned)

        X, y = self.forecaster._build_dataset(eng_scaled, target_scaled)
        # expected samples: len(eng) - (window + horizon) + 1
        expected = len(eng) - (self.forecaster.window + self.forecaster.forecast_horizon) + 1
        self.assertEqual(len(X), expected)
        self.assertEqual(X.shape[1:], (15, self.forecaster._n_eng))
        self.assertEqual(y.shape[1], 3 * 4)

    def test_predict_with_manual_scaler(self):
        """Predict returns (forecast_horizon, n_features) after manual model setup."""
        from sklearn.preprocessing import StandardScaler, MinMaxScaler

        # Build + fit scalers manually
        eng = engineer_features(self.toy_data)
        raw_aligned = self.toy_data[len(self.toy_data) - len(eng):]

        scaler = StandardScaler()
        scaler.fit(eng)
        tscaler = MinMaxScaler()
        tscaler.fit(raw_aligned)

        self.forecaster._scaler = scaler
        self.forecaster._target_scaler = tscaler
        self.forecaster._model  = self.forecaster._build_model()
        self.forecaster._ready  = True

        # 2-D window input (the standard case)
        window_2d = self.toy_data[-15:]
        pred = self.forecaster.predict(window_2d)
        self.assertEqual(pred.shape, (3, 4))

    def test_predict_1d_backward_compat(self):
        """1-D window input should be accepted without error."""
        from sklearn.preprocessing import StandardScaler, MinMaxScaler

        eng = engineer_features(self.toy_data)
        raw_aligned = self.toy_data[len(self.toy_data) - len(eng):]
        scaler = StandardScaler().fit(eng)
        tscaler = MinMaxScaler().fit(raw_aligned)

        self.forecaster._scaler = scaler
        self.forecaster._target_scaler = tscaler
        self.forecaster._model  = self.forecaster._build_model()
        self.forecaster._ready  = True

        window_1d = self.toy_data[-15:, 0]
        pred = self.forecaster.predict(window_1d)
        self.assertEqual(pred.shape, (3, 4))

    def test_save_and_load(self):
        """Save + load round-trip should restore all hyperparameters."""
        from sklearn.preprocessing import StandardScaler, MinMaxScaler

        eng = engineer_features(self.toy_data)
        raw_aligned = self.toy_data[len(self.toy_data) - len(eng):]
        scaler = StandardScaler().fit(eng)
        tscaler = MinMaxScaler().fit(raw_aligned)

        self.forecaster._scaler = scaler
        self.forecaster._target_scaler = tscaler
        self.forecaster._model  = self.forecaster._build_model()
        self.forecaster._ready  = True

        with tempfile.TemporaryDirectory() as tmpdir:
            self.forecaster.save(directory=tmpdir)

            loaded = LSTMForecaster()
            ok = loaded.load(directory=tmpdir)
            self.assertTrue(ok)
            self.assertTrue(loaded.is_ready())
            self.assertEqual(loaded.window, 15)
            self.assertEqual(loaded.forecast_horizon, 3)
            self.assertEqual(loaded.n_features, 4)
            self.assertEqual(loaded._n_lag, 5)
            self.assertEqual(loaded._roll_win, 5)
            # Check architecture tag in meta
            import json, os
            with open(os.path.join(tmpdir, "lstm_meta.json")) as meta_file:
                meta = json.load(meta_file)
            self.assertEqual(meta["architecture"], "CNN+BiLSTM+Attention")

    def test_get_lstm_singleton(self):
        lstm_inst = get_lstm()
        self.assertIsInstance(lstm_inst, LSTMForecaster)


class TestModuleConstants(unittest.TestCase):
    """Ensure exported constants match architecture spec."""

    def test_window_size(self):
        self.assertEqual(WINDOW_SIZE, 40)

    def test_forecast_horizon(self):
        self.assertEqual(FORECAST_HORIZON, 5)

    def test_n_features(self):
        self.assertEqual(N_FEATURES, 4)

    def test_n_eng_features(self):
        # 4 × (1 + 5 + 2) = 32
        self.assertEqual(N_ENG_FEATURES, 32)


if __name__ == "__main__":
    unittest.main()
