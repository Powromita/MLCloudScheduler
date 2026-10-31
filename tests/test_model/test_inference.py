import unittest
import numpy as np
from model.inference import (
    predict,
    predict_batch_quantiles,
    predict_interval,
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

    def test_baselines_always_available(self):
        res = predict(model_type="persistence", window=self.window_2d)
        self.assertEqual(res["cpu"], [40.0] * 5)
        self.assertTrue(model_is_ready("moving_average"))

    def test_quantiles_none_for_point_models(self):
        data = np.full((200, 4), 40.0)
        self.assertIsNone(predict_interval("persistence", self.window_2d))
        if model_is_ready("gbr"):
            self.assertIsNone(predict_batch_quantiles("gbr", data, [100, 150]))

    def test_lstm_quantiles_when_available(self):
        # The CNN-BiLSTM exposes P50/P90 once trained with the quantile head;
        # older single-head artifacts return None.
        if not model_is_ready("lstm"):
            self.skipTest("LSTM not trained")
        data = np.linspace(20, 80, 400)[:, None].repeat(4, axis=1)
        q = predict_batch_quantiles("lstm", data, [100, 200, 300])
        if q is None:
            self.skipTest("saved LSTM has no quantile head")
        self.assertEqual(q["p50"].shape, (3, 5, 4))
        self.assertTrue(np.all(q["p90"] >= q["p50"] - 1e-6))
        interval = predict_interval("lstm", data[:100])
        self.assertEqual(set(interval), {"p50", "p90"})
        self.assertEqual(len(interval["p90"]["cpu"]), 5)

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


class TestReadinessMeansLoadable(unittest.TestCase):
    def test_unloadable_artifact_is_not_ready(self):
        import json
        import os
        import tempfile
        from unittest import mock

        import model.inference as inf
        with tempfile.TemporaryDirectory() as d:
            for f in ("combined_meta.json", "lstm_model.pt", "gbr_model.pkl"):
                open(os.path.join(d, f), "w").write("{}")      # present but not a usable model
            json.dump({"weights": {}}, open(os.path.join(d, "combined_meta.json"), "w"))
            with mock.patch.object(inf, "MODEL_DIR", d):
                inf.invalidate_cache()
                self.assertFalse(inf.model_is_ready("combined"))
            inf.invalidate_cache()
