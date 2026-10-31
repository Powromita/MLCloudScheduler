from django.test import TestCase
from rest_framework.test import APIClient
from rest_framework import status
from .models import EvaluationResult
from .services import run_full_evaluation, get_latest_comparison


class EvaluationModelTests(TestCase):
    def test_evaluation_result_creation(self):
        res = EvaluationResult.objects.create(
            pattern="bitbrains_trace",
            steps=100,
            seed=42,
            r_overload_events=10,
            r_overload_rate=10.0,
            r_avg_cpu=70.0,
            r_total_cost=80.0,
            p_overload_events=2,
            p_overload_rate=2.0,
            p_avg_cpu=60.0,
            p_total_cost=95.0,
            overload_reduction=80.0,
            cost_difference=15.0,
        )
        self.assertEqual(res.overload_reduction, 80.0)
        self.assertIn("Eval [bitbrains_trace]", str(res))


class EvaluationServiceTests(TestCase):
    def test_run_full_evaluation_and_latest(self):
        res = run_full_evaluation(pattern="bitbrains_trace", steps=50, seed=42)
        self.assertIsInstance(res, EvaluationResult)
        self.assertEqual(res.pattern, "bitbrains_trace")

        latest = get_latest_comparison(pattern="bitbrains_trace")
        self.assertIn("id", latest)
        self.assertIn("overload_reduction", latest)
        self.assertEqual(latest["pattern"], "bitbrains_trace")


class EvaluationAPITests(TestCase):
    def setUp(self):
        self.client = APIClient()

    def test_evaluation_run_endpoint(self):
        payload = {"pattern": "bitbrains_trace", "steps": 50, "seed": 42}
        resp = self.client.post("/api/evaluation/run/", payload, format="json")
        self.assertEqual(resp.status_code, status.HTTP_201_CREATED)
        self.assertIn("overload_reduction", resp.data)

    def test_evaluation_list_endpoint(self):
        run_full_evaluation(pattern="bitbrains_trace", steps=50, seed=42)
        resp = self.client.get("/api/evaluation/")
        self.assertEqual(resp.status_code, status.HTTP_200_OK)
        self.assertGreaterEqual(len(resp.data), 1)

    def test_evaluation_comparison_endpoint(self):
        run_full_evaluation(pattern="bitbrains_trace", steps=50, seed=42)
        resp = self.client.get("/api/evaluation/comparison/?pattern=bitbrains_trace")
        self.assertEqual(resp.status_code, status.HTTP_200_OK)
        self.assertIn("overload_reduction", resp.data)
