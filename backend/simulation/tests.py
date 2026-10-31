from django.test import TestCase
from rest_framework.test import APIClient
from rest_framework import status
from .models import WorkloadRun, WorkloadDataPoint
from .services import generate_and_save
from .serializers import WorkloadRunSerializer, WorkloadDataPointSerializer


class SimulationModelTests(TestCase):
    def test_workload_run_creation(self):
        run = WorkloadRun.objects.create(
            pattern="bitbrains_trace",
            steps=50,
            seed=42,
            label="Test Run",
        )
        self.assertEqual(run.pattern, "bitbrains_trace")
        self.assertEqual(run.steps, 50)
        self.assertIn("bitbrains_trace", str(run))

    def test_workload_datapoint_creation(self):
        run = WorkloadRun.objects.create(pattern="bitbrains_trace", steps=10)
        dp = WorkloadDataPoint.objects.create(
            run=run,
            time_step=0,
            workload=35.5,
            memory_usage=25.0,
            network_io=15.0,
        )
        self.assertEqual(dp.run, run)
        self.assertEqual(dp.time_step, 0)
        self.assertIn("t=0", str(dp))


class SimulationServiceTests(TestCase):
    def test_generate_and_save_synthetic(self):
        run = generate_and_save(pattern="bitbrains_trace", steps=50, seed=123, label="Bitbrains Test")
        self.assertEqual(run.pattern, "bitbrains_trace")
        self.assertEqual(run.steps, 50)
        self.assertEqual(run.datapoints.count(), 50)

        first_dp = run.datapoints.first()
        self.assertEqual(first_dp.time_step, 0)
        self.assertGreaterEqual(first_dp.workload, 0)

    def test_generate_and_save_real_traces(self):
        # Bitbrains real-world cloud workload trace
        b_run = generate_and_save(pattern="bitbrains_trace", steps=50, seed=0)
        self.assertEqual(b_run.datapoints.count(), 50)
        self.assertEqual(b_run.pattern, "bitbrains_trace")
        first_dp = b_run.datapoints.first()
        self.assertTrue(hasattr(first_dp, "disk_io"))


class SimulationAPITests(TestCase):
    def setUp(self):
        self.client = APIClient()

    def test_generate_workload_endpoint(self):
        payload = {
            "pattern": "bitbrains_trace",
            "steps": 60,
            "seed": 99,
            "label": "API Test",
        }
        response = self.client.post("/api/simulation/generate/", payload, format="json")
        self.assertEqual(response.status_code, status.HTTP_201_CREATED)
        self.assertIn("id", response.data)
        self.assertEqual(response.data["pattern"], "bitbrains_trace")
        self.assertEqual(response.data["steps"], 60)

    def test_list_runs_endpoint(self):
        WorkloadRun.objects.create(pattern="bitbrains_trace", steps=50)

        response = self.client.get("/api/simulation/runs/")
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertEqual(len(response.data), 1)

    def test_get_and_delete_run_detail_endpoint(self):
        run = generate_and_save(pattern="bitbrains_trace", steps=50, seed=42)

        # GET detail
        detail_resp = self.client.get(f"/api/simulation/runs/{run.pk}/")
        self.assertEqual(detail_resp.status_code, status.HTTP_200_OK)
        self.assertIn("datapoints", detail_resp.data)
        self.assertEqual(len(detail_resp.data["datapoints"]), 50)

        # DELETE
        del_resp = self.client.delete(f"/api/simulation/runs/{run.pk}/")
        self.assertEqual(del_resp.status_code, status.HTTP_204_NO_CONTENT)
        self.assertFalse(WorkloadRun.objects.filter(pk=run.pk).exists())

    def test_trace_preview_endpoint(self):
        response = self.client.get("/api/simulation/trace-preview/", {"pattern": "bitbrains_trace", "steps": 50, "seed": 42})
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        self.assertIsInstance(response.data, list)
        self.assertEqual(len(response.data), 50)
        first_record = response.data[0]
        self.assertIn("timestamp", first_record)
        self.assertIn("cpu_usage", first_record)
        self.assertIn("memory_usage", first_record)
        self.assertIn("network_io", first_record)


class DatasetInfoTests(TestCase):
    def test_dataset_info_reports_split(self):
        response = APIClient().get("/api/simulation/dataset-info/")
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        split = response.data["split"]
        self.assertEqual(split["train"]["start"], 0)
        self.assertEqual(split["train"]["end"], split["val"]["start"])
        self.assertEqual(split["val"]["end"], split["test"]["start"])
        self.assertEqual(split["test"]["end"], response.data["n_steps"])
        self.assertIn("training_vms", response.data)
        self.assertIn("evaluation_vms", response.data)
