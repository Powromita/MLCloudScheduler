from unittest.mock import patch

from django.test import TestCase, override_settings
from rest_framework import status
from rest_framework.test import APIClient

from ml_model.models import ModelTrainingRun

from . import runner
from .models import Job


@override_settings(JOBS_SYNC=True)
class JobRunnerTests(TestCase):
    def test_submit_runs_inline_and_records_result(self):
        job = runner.submit("demo", lambda progress, x: {"double": x * 2}, x=21)
        self.assertEqual(job.status, "completed")
        self.assertEqual(job.result, {"double": 42})
        self.assertIsNotNone(job.finished_at)

    def test_failure_is_recorded(self):
        def boom(progress):
            raise ValueError("bad input")
        job = runner.submit("demo", boom)
        self.assertEqual(job.status, "failed")
        self.assertIn("bad input", job.error)

    def test_busy_when_another_job_is_running(self):
        running = Job.objects.create(kind="train:all", status="running")
        runner._active.add(running.pk)
        try:
            with self.assertRaises(runner.JobBusy):
                runner.submit("demo", lambda progress: {})
        finally:
            runner._active.discard(running.pk)

    def test_stale_jobs_from_a_restart_are_failed(self):
        stale = Job.objects.create(kind="train:all", status="running")
        self.assertEqual(runner.reap_stale(), 1)
        stale.refresh_from_db()
        self.assertEqual(stale.status, "failed")


@override_settings(JOBS_SYNC=True)
class JobAPITests(TestCase):
    def setUp(self):
        self.client = APIClient()

    @patch("ml_model.views.trigger_training")
    def test_train_returns_202_and_job_completes(self, fake_train):
        fake_train.return_value = ModelTrainingRun.objects.create(
            model_type="nlinear", status="completed", mae=1.0)
        resp = self.client.post("/api/ml/train/", {"model_type": "nlinear"}, format="json")
        self.assertEqual(resp.status_code, status.HTTP_202_ACCEPTED)
        detail = self.client.get(f"/api/jobs/{resp.data['job_id']}/")
        self.assertEqual(detail.data["status"], "completed")
        self.assertEqual(detail.data["result"]["runs"][0]["model_type"], "nlinear")

    def test_train_conflict_while_running(self):
        running = Job.objects.create(kind="train:all", status="running")
        runner._active.add(running.pk)
        try:
            resp = self.client.post("/api/ml/train/", {"model_type": "gbr"}, format="json")
            self.assertEqual(resp.status_code, status.HTTP_409_CONFLICT)
            self.assertEqual(resp.data["job"]["id"], running.pk)
        finally:
            runner._active.discard(running.pk)

    @patch("ml_model.statistical_validation.run_statistical_validation")
    def test_validation_job(self, fake_validate):
        fake_validate.return_value = {"n_vms": 3, "elapsed_seconds": 1.0, "win_rates": {},
                                      "per_vm": [], "forecast": {}}
        resp = self.client.post("/api/ml/statistical-validation/", {"n_vms": 2, "stride": 6},
                                format="json")
        self.assertEqual(resp.status_code, status.HTTP_202_ACCEPTED)
        job = Job.objects.get(pk=resp.data["job_id"])
        self.assertEqual(job.status, "completed")
        self.assertIn("id", job.result)

    def test_validation_rejects_bad_input(self):
        resp = self.client.post("/api/ml/statistical-validation/", {"n_vms": 500}, format="json")
        self.assertEqual(resp.status_code, status.HTTP_400_BAD_REQUEST)

    def test_job_list_and_missing_detail(self):
        Job.objects.create(kind="demo", status="completed")
        self.assertEqual(len(self.client.get("/api/jobs/?kind=demo").data), 1)
        self.assertEqual(self.client.get("/api/jobs/9999/").status_code, status.HTTP_404_NOT_FOUND)


class HealthAndValidationTests(TestCase):
    def setUp(self):
        self.client = APIClient()

    def test_health(self):
        resp = self.client.get("/api/health/")
        self.assertEqual(resp.status_code, status.HTTP_200_OK)
        self.assertEqual(resp.data["status"], "ok")
        self.assertIn("persistence", resp.data["models_ready"])

    def test_compare_models_rejects_bad_steps(self):
        resp = self.client.post("/api/ml/compare-models/", {"steps": "abc"}, format="json")
        self.assertEqual(resp.status_code, status.HTTP_400_BAD_REQUEST)

    def test_explain_rejects_negative_seed(self):
        resp = self.client.post("/api/ml/explain/", {"seed": -5}, format="json")
        self.assertEqual(resp.status_code, status.HTTP_400_BAD_REQUEST)
