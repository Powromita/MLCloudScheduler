import unittest
import tempfile
import numpy as np
from model.anomaly_detector import AnomalyDetector


class TestAnomalyDetector(unittest.TestCase):
    def setUp(self):
        self.detector = AnomalyDetector(z_threshold=2.5, rolling_window=10, contamination=0.05)
        # Generate some simple synthetic multi-resource data (50 steps x 3 features)
        rng = np.random.default_rng(42)
        base = rng.normal(loc=30, scale=2, size=(60, 3))
        # Add a couple of clear outlier points
        base[40] = [95.0, 90.0, 99.0]
        self.train_data = np.clip(base, 0, 100)

    def test_init_and_ready(self):
        det = AnomalyDetector()
        self.assertFalse(det.is_ready())
        self.assertEqual(det.z_threshold, 3.0)
        self.assertEqual(det.rolling_window, 30)

    def test_fit_and_diagnostics(self):
        result = self.detector.fit(self.train_data, verbose=False)
        self.assertTrue(self.detector.is_ready())
        self.assertIn("n_training_samples", result)
        self.assertIn("n_anomalies_detected", result)
        self.assertIn("anomaly_rate", result)
        self.assertEqual(result["n_training_samples"], len(self.train_data))

    def test_fit_1d_data(self):
        data_1d = self.train_data[:, 0]
        det = AnomalyDetector()
        result = det.fit(data_1d, verbose=False)
        self.assertTrue(det.is_ready())
        self.assertEqual(result["n_training_samples"], len(data_1d))

    def test_detect_normal_and_outlier(self):
        self.detector.fit(self.train_data, verbose=False)
        self.detector.reset()

        # Feed normal observations to build rolling history
        for _ in range(15):
            is_anom = self.detector.detect(np.array([30.0, 30.0, 30.0]))
            self.assertIsInstance(is_anom, bool)

        # Extreme outlier should trigger detection
        extreme_outlier = np.array([99.0, 99.0, 99.0])
        is_anom_extreme = self.detector.detect(extreme_outlier)
        self.assertTrue(is_anom_extreme)

    def test_detect_batch(self):
        self.detector.fit(self.train_data, verbose=False)
        batch = np.array([
            [30.0, 30.0, 30.0],
            [99.0, 99.0, 99.0],
            [31.0, 31.0, 31.0],
        ])
        flags = self.detector.detect_batch(batch)
        self.assertEqual(len(flags), 3)
        self.assertEqual(flags.dtype, bool)

    def test_save_and_load(self):
        self.detector.fit(self.train_data, verbose=False)
        with tempfile.TemporaryDirectory() as tmpdir:
            self.detector.save(directory=tmpdir)

            loaded_det = AnomalyDetector()
            loaded = loaded_det.load(directory=tmpdir)
            self.assertTrue(loaded)
            self.assertTrue(loaded_det.is_ready())
            self.assertEqual(loaded_det.z_threshold, 2.5)
            self.assertEqual(loaded_det.rolling_window, 10)

    def test_reset(self):
        self.detector.detect(np.array([30.0, 30.0, 30.0]))
        self.assertGreater(len(self.detector._history), 0)
        self.detector.reset()
        self.assertEqual(len(self.detector._history), 0)

    def test_uses_shared_model_dir(self):
        # Must save where every other model saves (config.MODEL_DIR honours
        # ML_MODEL_DIR); a private path once let a staging run write into models/.
        import model.anomaly_detector as ad
        import model.config as config
        self.assertEqual(ad.MODEL_DIR, config.MODEL_DIR)


if __name__ == "__main__":
    unittest.main()
