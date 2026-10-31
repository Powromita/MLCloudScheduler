from django.test import TestCase
from rest_framework.test import APIClient
from rest_framework import status
from scheduler.models import SchedulerRun
from .models import MetricRecord


class MetricModelTests(TestCase):
    def test_metric_record_creation(self):
        run = SchedulerRun.objects.create(
            scheduler_type="reactive",
            pattern="bitbrains_trace",
            steps=50,
            overload_events=4,
            avg_cpu=70.0,
            total_cost=50.0,
        )
        record = MetricRecord.objects.create(
            scheduler_run=run,
            scheduler_type="reactive",
            pattern="bitbrains_trace",
            steps=50,
            overload_events=4,
            overload_rate=8.0,
            avg_cpu=70.0,
            avg_capacity=5.0,
            total_cost=50.0,
        )
        self.assertEqual(record.scheduler_type, "reactive")
        self.assertIn("reactive", str(record))


class MetricAPITests(TestCase):
    def setUp(self):
        self.client = APIClient()
        SchedulerRun.objects.create(
            scheduler_type="reactive",
            pattern="bitbrains_trace",
            steps=50,
            overload_events=5,
            overload_rate=10.0,
            avg_cpu=65.0,
            avg_capacity=4.0,
            total_cost=45.0,
        )
        SchedulerRun.objects.create(
            scheduler_type="predictive",
            pattern="bitbrains_trace",
            steps=50,
            overload_events=1,
            overload_rate=2.0,
            avg_cpu=55.0,
            avg_capacity=5.0,
            total_cost=55.0,
        )

    def test_metric_list_endpoint(self):
        # All runs
        resp = self.client.get("/api/metrics/")
        self.assertEqual(resp.status_code, status.HTTP_200_OK)
        self.assertEqual(len(resp.data), 2)

        # Filter by type
        resp_type = self.client.get("/api/metrics/", {"type": "predictive"})
        self.assertEqual(resp_type.status_code, status.HTTP_200_OK)
        self.assertEqual(len(resp_type.data), 1)

        # Filter by pattern
        resp_pat = self.client.get("/api/metrics/", {"pattern": "bitbrains_trace"})
        self.assertEqual(resp_pat.status_code, status.HTTP_200_OK)
        self.assertEqual(len(resp_pat.data), 2)

    def test_metric_summary_endpoint(self):
        resp = self.client.get("/api/metrics/summary/")
        self.assertEqual(resp.status_code, status.HTTP_200_OK)
        self.assertIn("overall", resp.data)
        self.assertIn("reactive", resp.data)
        self.assertIn("predictive", resp.data)
        self.assertEqual(resp.data["overall"]["total_runs"], 2)
        self.assertEqual(resp.data["reactive"]["total_runs"], 1)
        self.assertEqual(resp.data["predictive"]["total_runs"], 1)
