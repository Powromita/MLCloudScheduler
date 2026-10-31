from django.test import TestCase
from rest_framework.test import APIClient
from rest_framework import status
from .models import AnomalyLogEntry


class AnomalyModelTests(TestCase):
    def test_anomaly_log_entry_creation(self):
        entry = AnomalyLogEntry.objects.create(
            time_step=15,
            cpu_usage=92.0,
            memory_usage=88.0,
            network_io=95.0,
            is_anomaly=True,
            z_score_flag=True,
            iforest_flag=False,
            pattern="bitbrains_trace",
            scheduler_type="predictive",
        )
        self.assertEqual(entry.time_step, 15)
        self.assertTrue(entry.is_anomaly)
        self.assertIn("t=15", str(entry))


class AnomalyAPITests(TestCase):
    def setUp(self):
        self.client = APIClient()
        AnomalyLogEntry.objects.create(
            time_step=5,
            cpu_usage=50.0,
            memory_usage=40.0,
            network_io=30.0,
            is_anomaly=False,
            z_score_flag=False,
            iforest_flag=False,
            scheduler_type="predictive",
        )
        AnomalyLogEntry.objects.create(
            time_step=10,
            cpu_usage=95.0,
            memory_usage=90.0,
            network_io=85.0,
            is_anomaly=True,
            z_score_flag=True,
            iforest_flag=True,
            scheduler_type="predictive",
        )

    def test_anomaly_logs_endpoint(self):
        resp = self.client.get("/api/anomaly/logs/")
        self.assertEqual(resp.status_code, status.HTTP_200_OK)
        self.assertEqual(len(resp.data), 2)

    def test_anomaly_summary_endpoint(self):
        resp = self.client.get("/api/anomaly/summary/")
        self.assertEqual(resp.status_code, status.HTTP_200_OK)
        self.assertEqual(resp.data["total_checked"], 2)
        self.assertEqual(resp.data["total_anomalies"], 1)
        self.assertEqual(resp.data["anomaly_rate"], 50.0)
        self.assertEqual(resp.data["z_score_flags"], 1)
        self.assertEqual(resp.data["iforest_flags"], 1)
