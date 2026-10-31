import unittest
import tempfile
import numpy as np
from model.arima_model import ARIMAForecaster, _fit_arima_safe, get_arima


class TestARIMAForecaster(unittest.TestCase):
    def setUp(self):
        self.forecaster = ARIMAForecaster(order=(1, 0, 1), n_features=4)
        # Small smooth periodic data to allow quick test convergence
        t = np.linspace(0, 4 * np.pi, 50)
        c0 = 40.0 + 10.0 * np.sin(t)
        c1 = 30.0 + 8.0 * np.cos(t)
        c2 = 25.0 + 5.0 * np.sin(2 * t)
        c3 = 20.0 + 4.0 * np.cos(2 * t)
        self.toy_data = np.column_stack([c0, c1, c2, c3])

    def test_init_and_ready(self):
        f = ARIMAForecaster(order=(1, 1, 1), n_features=4)
        self.assertFalse(f.is_ready())
        self.assertEqual(f.n_features, 4)
        self.assertEqual(f.default_order, (1, 1, 1))

    def test_fit_arima_safe(self):
        series = [10.0, 12.0, 15.0, 14.0, 16.0, 18.0, 20.0, 22.0]
        model = _fit_arima_safe(series, order=(1, 0, 0))
        self.assertIsNotNone(model)
        forecast = model.forecast(steps=2)
        self.assertEqual(len(forecast), 2)

    def test_fit_and_metrics(self):
        # Test fitting on a short series (with small order to be fast)
        self.forecaster.default_order = (1, 0, 0)
        metrics = self.forecaster.fit(self.toy_data, verbose=False)
        self.assertTrue(self.forecaster.is_ready())
        self.assertIn("r2", metrics)
        self.assertIn("rmse", metrics)
        self.assertIn("mae", metrics)

    def test_predict_2d_and_1d(self):
        # Manually set ready state and orders for fast prediction test
        self.forecaster._ready = True
        self.forecaster._orders = [(1, 0, 0), (1, 0, 0), (1, 0, 0), (1, 0, 0)]

        # 2D window (20 steps x 4 features)
        window_2d = self.toy_data[-20:]
        preds_2d = self.forecaster.predict(window_2d, steps=5)
        self.assertEqual(preds_2d.shape, (5, 4))
        self.assertTrue(np.all(preds_2d >= 0))
        self.assertTrue(np.all(preds_2d <= 100))

        # 1D window (backward compatibility)
        window_1d = self.toy_data[-20:, 0]
        preds_1d = self.forecaster.predict(window_1d, steps=5)
        self.assertEqual(preds_1d.shape, (5, 4))

    def test_save_and_load(self):
        self.forecaster._ready = True
        self.forecaster._history = self.toy_data
        self.forecaster._orders = [(1, 0, 1), (1, 0, 1), (1, 0, 1), (1, 0, 1)]

        with tempfile.TemporaryDirectory() as tmpdir:
            self.forecaster.save(directory=tmpdir)

            loaded_f = ARIMAForecaster()
            ok = loaded_f.load(directory=tmpdir)
            self.assertTrue(ok)
            self.assertTrue(loaded_f.is_ready())
            self.assertEqual(loaded_f.n_features, 4)
            self.assertEqual(len(loaded_f._orders), 4)

    def test_get_arima_singleton(self):
        arima_inst = get_arima()
        self.assertIsInstance(arima_inst, ARIMAForecaster)


if __name__ == "__main__":
    unittest.main()
