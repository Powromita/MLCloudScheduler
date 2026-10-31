from django.test import TestCase
from rest_framework.test import APIClient
from rest_framework import status
from unittest.mock import patch
from .models import ModelTrainingRun, ModelComparisonResult, StatisticalValidationRun
from .services import get_model_status, run_inference, run_inference_all


class MLModelDatabaseTests(TestCase):
    def test_model_training_run_creation(self):
        run = ModelTrainingRun.objects.create(
            model_type="lstm",
            status="completed",
            r2=0.92,
            rmse=3.14,
            mae=2.5,
            accuracy=0.88,
        )
        self.assertEqual(run.model_type, "lstm")
        self.assertIn("lstm", str(run))

    def test_model_comparison_result_creation(self):
        comp = ModelComparisonResult.objects.create(
            pattern="bitbrains_trace",
            series_length=150,
            best_model="combined",
            gbr_r2=0.85,
            lstm_r2=0.91,
            arima_r2=0.80,
            combined_r2=0.93,
        )
        self.assertEqual(comp.best_model, "combined")

    def test_statistical_validation_run_creation(self):
        val = StatisticalValidationRun.objects.create(
            n_runs=5,
            pattern="bitbrains_trace",
            lstm_win_rate=0.8,
            lstm_mean_r2=0.92,
            full_results={"test": True},
        )
        self.assertEqual(val.n_runs, 5)
        self.assertIn("Validation 5 runs", str(val))


class MLModelServiceTests(TestCase):
    def test_get_model_status(self):
        status_dict = get_model_status()
        self.assertIn("statuses", status_dict)
        for mt in ("gbr", "lstm", "arima", "combined"):
            self.assertIn(mt, status_dict)
            self.assertIn("ready", status_dict[mt])

    def test_run_inference(self):
        history = [40.0] * 20
        res = run_inference(history, model_type="gbr")
        # Either prediction or error if model not ready
        self.assertTrue("prediction" in res or "error" in res)

    def test_run_inference_all(self):
        history = [40.0] * 20
        res = run_inference_all(history)
        self.assertIn("statuses", res)
        self.assertIn("predictions", res)


class MLModelAPITests(TestCase):
    def setUp(self):
        self.client = APIClient()

    def test_model_status_endpoint(self):
        response = self.client.get("/api/ml/status/")
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertIn("statuses", response.data)

    def test_model_history_endpoint(self):
        ModelTrainingRun.objects.create(model_type="gbr", status="completed", r2=0.88)
        response = self.client.get("/api/ml/history/")
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(len(response.data), 1)

    def test_predict_endpoint(self):
        payload = {
            "model_type": "gbr",
            "history": [35.0] * 20,
        }
        response = self.client.post("/api/ml/predict/", payload, format="json")
        self.assertEqual(response.status_code, status.HTTP_200_OK)

    def test_predict_all_endpoint(self):
        payload = {
            "history": [35.0] * 20,
        }
        response = self.client.post("/api/ml/predict-all/", payload, format="json")
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertIn("statuses", response.data)
        self.assertIn("predictions", response.data)

    def test_compare_models_list_and_post(self):
        # GET list
        ModelComparisonResult.objects.create(pattern="bitbrains_trace", best_model="lstm")
        get_resp = self.client.get("/api/ml/compare-models/")
        self.assertEqual(get_resp.status_code, status.HTTP_200_OK)
        self.assertEqual(len(get_resp.data), 1)

    def test_statistical_validation_list(self):
        StatisticalValidationRun.objects.create(n_runs=10, lstm_win_rate=0.7)
        resp = self.client.get("/api/ml/statistical-validation/")
        self.assertEqual(resp.status_code, status.HTTP_200_OK)
        self.assertEqual(len(resp.data), 1)


class MLResearchAPITests(TestCase):
    def setUp(self):
        self.client = APIClient()

    def test_status_includes_baselines_and_meta(self):
        response = self.client.get("/api/ml/status/")
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        for mt in ("persistence", "moving_average"):
            self.assertIn(mt, response.data)
            self.assertTrue(response.data[mt]["ready"])
            self.assertTrue(response.data[mt]["baseline"])
        self.assertIn("meta", response.data)

    def test_predict_accepts_multi_resource_history(self):
        history = [[50.0, 20.0, 3.0, 2.0]] * 30
        response = self.client.post("/api/ml/predict/", {"model_type": "persistence",
                                                         "history": history}, format="json")
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(response.data["prediction"]["cpu"], [50.0] * 5)
        self.assertEqual(response.data["prediction"]["memory"], [20.0] * 5)

    def test_predict_rejects_bad_rows(self):
        response = self.client.post("/api/ml/predict/", {"history": [[1, 2]] * 20}, format="json")
        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)

    def test_experiment_results_endpoint(self):
        response = self.client.get("/api/ml/experiment-results/")
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertIn("available", response.data)

    def test_unknown_figure_404(self):
        response = self.client.get("/api/ml/experiment-results/figures/secret.txt/")
        self.assertEqual(response.status_code, status.HTTP_404_NOT_FOUND)

    def test_compare_models_uses_test_segment_and_baselines(self):
        response = self.client.post("/api/ml/compare-models/", {"steps": 60, "seed": 0}, format="json")
        self.assertEqual(response.status_code, status.HTTP_201_CREATED)
        self.assertEqual(response.data["segment"], "test")
        self.assertIn("persistence", response.data["metrics"])
        self.assertEqual(response.data["metrics"]["persistence"]["skill"], 0.0)


class ResearchOutputsTests(TestCase):
    def setUp(self):
        self.client = APIClient()

    def _with_experiment_dir(self, files: dict):
        import json
        import tempfile
        from unittest.mock import patch
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for name, payload in files.items():
            with open(f"{tmp.name}/{name}", "w") as fh:
                json.dump(payload, fh)
        patcher = patch("ml_model.views.EXPERIMENT_DIR", tmp.name)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_experiment_results_include_ablation_when_present(self):
        ablation = {"variants": [{"name": "full", "test_mae_mean": 4.0}]}
        self._with_experiment_dir({"summary.json": {"meta": {}}, "ablation.json": ablation})
        resp = self.client.get("/api/ml/experiment-results/")
        self.assertEqual(resp.status_code, status.HTTP_200_OK)
        self.assertTrue(resp.data["available"])
        self.assertEqual(resp.data["ablation"]["variants"][0]["name"], "full")

    def test_experiment_results_without_ablation(self):
        self._with_experiment_dir({"summary.json": {"meta": {}}})
        resp = self.client.get("/api/ml/experiment-results/")
        self.assertNotIn("ablation", resp.data)

    def test_experiment_results_unavailable(self):
        self._with_experiment_dir({})
        resp = self.client.get("/api/ml/experiment-results/")
        self.assertFalse(resp.data["available"])

    def test_compare_models_lstm_p90_is_optional_and_aligned(self):
        resp = self.client.post("/api/ml/compare-models/", {"steps": 60, "seed": 0}, format="json")
        self.assertEqual(resp.status_code, status.HTTP_201_CREATED)
        chart = resp.data["chart"]
        if "lstm_p90" in chart:
            self.assertEqual(len(chart["lstm_p90"]), len(chart["timestamps"]))


class ExplainEndpointTests(TestCase):
    def setUp(self):
        self.client = APIClient()

    def test_explain_returns_payload_or_503(self):
        resp = self.client.post("/api/ml/explain/", {"seed": 10}, format="json")
        self.assertIn(resp.status_code, (status.HTTP_200_OK, status.HTTP_503_SERVICE_UNAVAILABLE))
        if resp.status_code == status.HTTP_200_OK:
            self.assertEqual(resp.data["offset"], 10)
            self.assertAlmostEqual(sum(resp.data["attention"]), 1.0, places=3)
            self.assertIn("p50", resp.data)   # p90 only for models trained with the quantile head
        else:
            self.assertIn("error", resp.data)

    def test_explain_uses_patched_model(self):
        fake = {"attention": [0.5, 0.5], "attention_step_span": 2,
                "history": {"cpu": [1, 2, 3, 4]}, "p50": {"cpu": [1] * 5}, "p90": {"cpu": [2] * 5}}
        with patch("model.inference.explain_lstm", create=True, return_value=fake) as m:
            resp = self.client.post("/api/ml/explain/", {"seed": 3}, format="json")
        self.assertEqual(resp.status_code, status.HTTP_200_OK)
        self.assertEqual(resp.data["offset"], 3)
        self.assertEqual(resp.data["attention"], [0.5, 0.5])
        history = m.call_args[0][0]
        self.assertEqual(history.shape[1], 4)          # rows before the target, 4 resources

    def test_explain_none_is_503(self):
        with patch("model.inference.explain_lstm", create=True, return_value=None):
            resp = self.client.post("/api/ml/explain/", {}, format="json")
        self.assertEqual(resp.status_code, status.HTTP_503_SERVICE_UNAVAILABLE)

    def test_explain_bad_seed(self):
        resp = self.client.post("/api/ml/explain/", {"seed": "abc"}, format="json")
        self.assertEqual(resp.status_code, status.HTTP_400_BAD_REQUEST)
