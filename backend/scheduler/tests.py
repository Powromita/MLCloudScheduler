from django.test import TestCase
from rest_framework.test import APIClient
from rest_framework import status
from .models import SchedulerRun, SchedulerAction
from .services import run_reactive, run_predictive, run_comparison


class SchedulerModelTests(TestCase):
    def test_scheduler_run_creation(self):
        run = SchedulerRun.objects.create(
            scheduler_type="reactive",
            pattern="bitbrains_trace",
            steps=50,
            seed=42,
            overload_events=5,
            avg_cpu=60.0,
        )
        self.assertEqual(run.scheduler_type, "reactive")
        self.assertIn("reactive", str(run))

    def test_scheduler_action_creation(self):
        run = SchedulerRun.objects.create(scheduler_type="predictive", steps=50)
        action = SchedulerAction.objects.create(
            run=run,
            time_step=0,
            workload=45.0,
            capacity=5,
            cpu_usage=55.0,
            action="hold",
            trigger_resource="none",
        )
        self.assertEqual(action.run, run)
        self.assertEqual(action.action, "hold")


class SchedulerServiceTests(TestCase):
    def test_run_reactive_service(self):
        run = run_reactive(pattern="bitbrains_trace", steps=50, seed=42)
        self.assertEqual(run.scheduler_type, "reactive")
        self.assertEqual(run.steps, 50)
        self.assertEqual(run.actions.count(), 50)

    def test_run_predictive_service(self):
        run = run_predictive(pattern="bitbrains_trace", steps=50, seed=42)
        self.assertEqual(run.scheduler_type, "predictive")
        self.assertEqual(run.steps, 50)
        self.assertEqual(run.actions.count(), 50)

    def test_run_comparison_service(self):
        result = run_comparison(pattern="bitbrains_trace", steps=50, seed=42)
        self.assertIn("reactive_id", result)
        self.assertIn("predictive_id", result)
        self.assertTrue(SchedulerRun.objects.filter(pk=result["reactive_id"]).exists())
        self.assertTrue(SchedulerRun.objects.filter(pk=result["predictive_id"]).exists())


class SchedulerAPITests(TestCase):
    def setUp(self):
        self.client = APIClient()

    def test_reactive_endpoint(self):
        payload = {"pattern": "bitbrains_trace", "steps": 50, "seed": 42}
        response = self.client.post("/api/scheduler/reactive/", payload, format="json")
        self.assertEqual(response.status_code, status.HTTP_201_CREATED)
        self.assertEqual(response.data["scheduler_type"], "reactive")

    def test_predictive_endpoint(self):
        payload = {"pattern": "bitbrains_trace", "steps": 50, "seed": 42}
        response = self.client.post("/api/scheduler/predictive/", payload, format="json")
        self.assertEqual(response.status_code, status.HTTP_201_CREATED)
        self.assertEqual(response.data["scheduler_type"], "predictive")

    def test_compare_endpoint(self):
        payload = {"pattern": "bitbrains_trace", "steps": 50, "seed": 42}
        response = self.client.post("/api/scheduler/compare/", payload, format="json")
        self.assertEqual(response.status_code, status.HTTP_201_CREATED)
        self.assertIn("reactive", response.data)
        self.assertIn("predictive", response.data)

    def test_runs_list_and_detail_endpoint(self):
        run = run_reactive(pattern="bitbrains_trace", steps=50, seed=42)

        list_resp = self.client.get("/api/scheduler/runs/")
        self.assertEqual(list_resp.status_code, status.HTTP_200_OK)
        self.assertGreaterEqual(len(list_resp.data), 1)

        detail_resp = self.client.get(f"/api/scheduler/runs/{run.pk}/")
        self.assertEqual(detail_resp.status_code, status.HTTP_200_OK)
        self.assertIn("actions", detail_resp.data)
        self.assertEqual(len(detail_resp.data["actions"]), 50)


class SchedulerResearchTests(TestCase):
    """Behaviour added with the leak-free evaluation."""

    def setUp(self):
        self.client = APIClient()

    def test_run_records_unmet_demand_and_settings(self):
        run = run_predictive(pattern="bitbrains_trace", steps=60, seed=0, target_util=0.6,
                             model_type="persistence", use_margin=True)
        self.assertEqual(run.target_util, 0.6)
        self.assertEqual(run.forecast_model, "persistence")
        self.assertTrue(run.use_margin)
        self.assertGreaterEqual(run.sla_violation_rate, 0.0)
        self.assertLessEqual(run.sla_violation_rate, 100.0)

    def test_predictive_with_persistence_matches_reactive(self):
        # Sanity check: forecasting "no change" without a margin is the reactive rule.
        r = run_reactive(pattern="bitbrains_trace", steps=80, seed=10)
        p = run_predictive(pattern="bitbrains_trace", steps=80, seed=10,
                           model_type="persistence", use_margin=False)
        self.assertEqual(r.avg_capacity, p.avg_capacity)
        self.assertEqual(r.sla_violations, p.sla_violations)

    def test_compare_endpoint_with_oracle(self):
        payload = {"steps": 60, "seed": 0, "include_oracle": True, "model_type": "persistence"}
        response = self.client.post("/api/scheduler/compare/", payload, format="json")
        self.assertEqual(response.status_code, status.HTTP_201_CREATED)
        self.assertIn("oracle", response.data)
        self.assertEqual(response.data["oracle"]["scheduler_type"], "oracle")
        # The oracle knows the future, so it never has more unmet demand than reactive.
        self.assertLessEqual(response.data["oracle"]["sla_violations"],
                             response.data["reactive"]["sla_violations"])

    def test_invalid_target_rejected(self):
        response = self.client.post("/api/scheduler/reactive/", {"target_util": 1.5}, format="json")
        self.assertEqual(response.status_code, status.HTTP_400_BAD_REQUEST)


class WhatIfTests(TestCase):
    """What-if simulator: schedulers on demand supplied by the user."""

    def setUp(self):
        self.client = APIClient()
        # 64 history steps at 30, then 40 steps with a burst to 90 on network.
        base = [30.0] * 104
        net = [20.0] * 64 + [20.0] * 10 + [90.0] * 10 + [20.0] * 20
        self.payload = {"demand": {"cpu": base, "memory": base, "network": net, "disk": base},
                        "warmup": 64, "model_type": "persistence", "delay_minutes": 15}

    def test_returns_all_resources_and_schedulers(self):
        response = self.client.post("/api/scheduler/what-if/", self.payload, format="json")
        self.assertEqual(response.status_code, status.HTTP_200_OK)
        body = response.data
        self.assertEqual(body["steps"], 40)
        self.assertEqual(set(body["demand"]), {"cpu", "memory", "network", "disk"})
        self.assertEqual(set(body["schedulers"]), {"reactive", "predictive", "oracle"})
        for sched in body["schedulers"].values():
            self.assertEqual(len(sched["capacity"]), 40)
        self.assertEqual(len(body["forecast"]["network"]), 40)

    def test_burst_causes_reactive_unmet_demand_but_not_oracle(self):
        body = self.client.post("/api/scheduler/what-if/", self.payload, format="json").data
        self.assertGreater(body["schedulers"]["reactive"]["unmet_by_resource"]["network"], 0)
        self.assertEqual(body["schedulers"]["oracle"]["unmet_steps"], 0)

    def test_short_series_are_padded_with_history(self):
        payload = {"demand": {"cpu": [40.0] * 20}, "model_type": "persistence"}
        body = self.client.post("/api/scheduler/what-if/", payload, format="json").data
        self.assertEqual(body["steps"], 20)
        self.assertEqual(body["warmup"], 64)

    def test_rejects_out_of_range_and_too_short_input(self):
        bad = {"demand": {"cpu": [150.0] * 20}}
        self.assertEqual(self.client.post("/api/scheduler/what-if/", bad, format="json").status_code, 400)
        short = {"demand": {"cpu": [40.0] * 5}}
        self.assertEqual(self.client.post("/api/scheduler/what-if/", short, format="json").status_code, 400)

    def test_compare_returns_demand_for_all_resources(self):
        payload = {"steps": 60, "seed": 0, "model_type": "persistence"}
        body = self.client.post("/api/scheduler/compare/", payload, format="json").data
        self.assertEqual(set(body["demand"]), {"cpu", "memory", "network", "disk"})
        self.assertEqual(len(body["demand"]["cpu"]), len(body["reactive"]["actions"]))


class RealSliceTests(TestCase):
    def setUp(self):
        self.client = APIClient()

    def test_real_slice_has_history_and_runs_through_what_if(self):
        body = self.client.get("/api/scheduler/real-slice/", {"vm": "primary", "steps": 48}).data
        self.assertEqual(body["warmup"], 64)
        self.assertEqual(len(body["demand"]["cpu"]), 64 + 48)
        self.assertIn("primary", body["vms"])
        run = self.client.post("/api/scheduler/what-if/", {
            "demand": body["demand"], "warmup": body["warmup"], "model_type": "persistence"},
            format="json").data
        self.assertEqual(run["steps"], 48)

    def test_unknown_vm_rejected(self):
        self.assertEqual(self.client.get("/api/scheduler/real-slice/", {"vm": "nope"}).status_code, 400)
