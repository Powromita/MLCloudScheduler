import unittest
import tempfile
from unittest.mock import MagicMock
import numpy as np
from model.combined_model import CombinedForecaster, get_combined


class TestCombinedForecaster(unittest.TestCase):
    def setUp(self):
        self.combined = CombinedForecaster()

    def test_init_weights(self):
        self.assertFalse(self.combined.is_ready())
        self.assertEqual(self.combined.w_lstm["cpu"], 0.5)
        self.assertEqual(self.combined.w_arima["cpu"], 0.5)

    def test_weight_computation_from_metrics(self):
        # Set dummy metrics where LSTM has lower RMSE on CPU, ARIMA lower on Memory
        lstm_metrics = {
            "cpu_rmse": 2.0,
            "memory_rmse": 5.0,
            "network_rmse": 3.0,
        }
        arima_metrics = {
            "cpu_rmse": 4.0,
            "memory_rmse": 2.5,
            "network_rmse": 3.0,
        }

        # Mock component models
        self.combined.lstm.load = MagicMock(return_value=True)
        self.combined.arima.load = MagicMock(return_value=True)
        self.combined.lstm.predict = MagicMock(return_value=np.full((5, 4), 50.0))
        self.combined.arima.predict = MagicMock(return_value=np.full((5, 4), 40.0))

        toy_data = np.full((100, 4), 30.0)
        self.combined.fit(toy_data, verbose=False, lstm_metrics=lstm_metrics, arima_metrics=arima_metrics)

        # On CPU: lstm_rmse=2, arima_rmse=4 -> inv_l = 0.5, inv_a = 0.25 -> w_lstm = 0.5/0.75 = ~0.667
        self.assertGreater(self.combined.w_lstm["cpu"], self.combined.w_arima["cpu"])
        # On Memory: lstm_rmse=5, arima_rmse=2.5 -> arima should have higher weight
        self.assertGreater(self.combined.w_arima["memory"], self.combined.w_lstm["memory"])
        # Weights should sum to 1.0 for each resource
        for r in ["cpu", "memory", "network", "disk"]:
            self.assertAlmostEqual(self.combined.w_lstm[r] + self.combined.w_arima[r], 1.0, places=4)

    def test_predict(self):
        self.combined._ready = True
        self.combined.w_lstm = {"cpu": 0.6, "memory": 0.4, "network": 0.5, "disk": 0.5}
        self.combined.w_arima = {"cpu": 0.4, "memory": 0.6, "network": 0.5, "disk": 0.5}

        # Mock predictions (horizon=5, features=4)
        self.combined.lstm.predict = MagicMock(return_value=np.ones((5, 4)) * 100.0)
        self.combined.arima.predict = MagicMock(return_value=np.zeros((5, 4)))

        window = np.zeros((20, 4))
        pred = self.combined.predict(window)

        self.assertEqual(pred.shape, (5, 4))
        # For CPU: 0.6 * 100 + 0.4 * 0 = 60.0
        self.assertAlmostEqual(pred[0, 0], 60.0, places=3)
        # For Memory: 0.4 * 100 + 0.6 * 0 = 40.0
        self.assertAlmostEqual(pred[0, 1], 40.0, places=3)

    def test_save_and_load(self):
        self.combined._ready = True
        self.combined.w_lstm = {"cpu": 0.7, "memory": 0.3, "network": 0.5}
        self.combined.w_arima = {"cpu": 0.3, "memory": 0.7, "network": 0.5}

        # Mock component load methods to return True
        self.combined.lstm.load = MagicMock(return_value=True)
        self.combined.arima.load = MagicMock(return_value=True)

        with tempfile.TemporaryDirectory() as tmpdir:
            self.combined.save(directory=tmpdir)

            loaded = CombinedForecaster()
            loaded.lstm.load = MagicMock(return_value=True)
            loaded.arima.load = MagicMock(return_value=True)

            ok = loaded.load(directory=tmpdir)
            self.assertTrue(ok)
            self.assertAlmostEqual(loaded.w_lstm["cpu"], 0.7, places=3)
            self.assertAlmostEqual(loaded.w_arima["memory"], 0.7, places=3)

    def test_get_combined_singleton(self):
        inst = get_combined()
        self.assertIsInstance(inst, CombinedForecaster)


if __name__ == "__main__":
    unittest.main()
