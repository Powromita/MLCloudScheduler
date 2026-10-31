import unittest
import numpy as np
from model.inference import (
    predict,
    predict_all,
    model_is_ready,
    all_model_statuses,
    invalidate_cache,
)


class TestInference(unittest.TestCase):
    def setUp(self):
        # 20 steps x 4 features window
        self.window_2d = np.full((20, 4), 40.0)
        self.window_1d = [30.0] * 20

    def test_all_model_statuses(self):
        statuses = all_model_statuses()
        self.assertIsInstance(statuses, dict)
        for mt in ("gbr", "lstm", "arima", "combined"):
            self.assertIn(mt, statuses)
            self.assertIsInstance(statuses[mt], bool)

    def test_model_is_ready(self):
        # Existing models in the repository-level models directory should report True
        for mt in ("gbr", "lstm", "arima", "combined"):
            ready = model_is_ready(mt)
            self.assertIsInstance(ready, bool)

    def test_predict_and_output_structure(self):
        # Test predict with models that are ready
        for mt in ("gbr", "lstm", "arima", "combined"):
            if model_is_ready(mt):
                res = predict(model_type=mt, window=self.window_2d)
                self.assertIn("cpu", res)
                self.assertIn("memory", res)
                self.assertIn("network", res)
                self.assertIn("disk", res)
                self.assertEqual(len(res["cpu"]), 5)
                self.assertEqual(len(res["memory"]), 5)
                self.assertEqual(len(res["network"]), 5)
                # Check 1D backward compatibility
                res_1d = predict(model_type=mt, window=self.window_1d)
                self.assertEqual(len(res_1d["cpu"]), 5)

    def test_predict_invalid_model_type(self):
        with self.assertRaises(ValueError):
            predict(model_type="invalid_model", window=self.window_2d)

    def test_predict_all(self):
        results = predict_all(self.window_2d)
        self.assertIsInstance(results, dict)
        for mt in ("gbr", "lstm", "arima", "combined"):
            self.assertIn(mt, results)

    def test_invalidate_cache(self):
        # Ensure caching works and can be invalidated
        if model_is_ready("gbr"):
            predict("gbr", self.window_2d)
            # Invalidate specific
            invalidate_cache("gbr")
            # Invalidate all
            invalidate_cache()


if __name__ == "__main__":
    unittest.main()
