"""scheduler/views.py"""

import logging

from rest_framework import status
from rest_framework.response import Response
from rest_framework.views import APIView

from .models import SchedulerRun
from .serializers import (RunSchedulerSerializer, SchedulerRunDetailSerializer,
                          SchedulerRunSummarySerializer, WhatIfSerializer)
from .services import real_test_slice, run_oracle, run_predictive, run_reactive, run_what_if

logger = logging.getLogger(__name__)


def _params(d: dict) -> dict:
    return {"pattern": d["pattern"], "steps": d["steps"], "seed": d["seed"],
            "target_util": d["target_util"]}


class RunReactiveView(APIView):
    def post(self, request):
        ser = RunSchedulerSerializer(data=request.data)
        if not ser.is_valid():
            return Response(ser.errors, status=status.HTTP_400_BAD_REQUEST)
        try:
            run = run_reactive(**_params(ser.validated_data))
            return Response(SchedulerRunDetailSerializer(run).data, status=status.HTTP_201_CREATED)
        except Exception as exc:
            logger.exception("Reactive scheduler failed")
            return Response({"error": str(exc)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


class RunPredictiveView(APIView):
    def post(self, request):
        ser = RunSchedulerSerializer(data=request.data)
        if not ser.is_valid():
            return Response(ser.errors, status=status.HTTP_400_BAD_REQUEST)
        d = ser.validated_data
        try:
            run = run_predictive(**_params(d), model_type=d.get("model_type"),
                                 use_margin=d["use_margin"])
            return Response(SchedulerRunDetailSerializer(run).data, status=status.HTTP_201_CREATED)
        except Exception as exc:
            logger.exception("Predictive scheduler failed")
            return Response({"error": str(exc)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


def _slice_demand(steps: int, seed: int) -> dict:
    """Raw demand of all four resources for the simulated test slice (for charts)."""
    from model.workload_generator import test_slice_with_context
    data, warmup = test_slice_with_context(steps=steps, offset=seed)
    measured = data[warmup:]
    return {k: [round(float(x), 3) for x in measured[:, i]]
            for i, k in enumerate(("cpu", "memory", "network", "disk"))}


class WhatIfView(APIView):
    """POST /api/scheduler/what-if/ — schedulers on demand the user supplies (not stored)."""

    def post(self, request):
        ser = WhatIfSerializer(data=request.data)
        if not ser.is_valid():
            return Response(ser.errors, status=status.HTTP_400_BAD_REQUEST)
        d = ser.validated_data
        try:
            body = run_what_if(d["demand"], warmup=d["warmup"], target_util=d["target_util"],
                               delay_steps=d["delay_minutes"] // 5, model_type=d.get("model_type"),
                               use_margin=d["use_margin"], include_oracle=d["include_oracle"])
            return Response(body)
        except Exception as exc:
            logger.exception("What-if run failed")
            return Response({"error": str(exc)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


class RealSliceView(APIView):
    """GET /api/scheduler/real-slice/?vm=243&offset=0&steps=144 — a real test-period slice."""

    def get(self, request):
        try:
            body = real_test_slice(request.query_params.get("vm", "primary"),
                                   int(request.query_params.get("offset", 0)),
                                   int(request.query_params.get("steps", 144)))
            return Response(body)
        except ValueError as exc:
            return Response({"error": str(exc)}, status=status.HTTP_400_BAD_REQUEST)


class RunComparisonView(APIView):
    """POST /api/scheduler/compare/ — reactive vs predictive (and optionally oracle)."""

    def post(self, request):
        ser = RunSchedulerSerializer(data=request.data)
        if not ser.is_valid():
            return Response(ser.errors, status=status.HTTP_400_BAD_REQUEST)
        d = ser.validated_data
        try:
            from evaluation.services import run_full_evaluation
            eval_res = run_full_evaluation(d["pattern"], d["steps"], d["seed"],
                                           target_util=d["target_util"],
                                           model_type=d.get("model_type"),
                                           use_margin=d["use_margin"])
            body = {
                "evaluation_id": eval_res.pk,
                "reactive": SchedulerRunDetailSerializer(
                    SchedulerRun.objects.get(pk=eval_res.reactive_run_id)).data,
                "predictive": SchedulerRunDetailSerializer(
                    SchedulerRun.objects.get(pk=eval_res.predictive_run_id)).data,
            }
            if d["include_oracle"]:
                body["oracle"] = SchedulerRunDetailSerializer(run_oracle(**_params(d))).data
            body["demand"] = _slice_demand(d["steps"], d["seed"])
            return Response(body, status=status.HTTP_201_CREATED)
        except Exception as exc:
            logger.exception("Comparison run failed")
            return Response({"error": str(exc)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


class SchedulerRunListView(APIView):
    def get(self, request):
        runs = SchedulerRun.objects.all()[:200]
        return Response(SchedulerRunSummarySerializer(runs, many=True).data)


class SchedulerRunDetailView(APIView):
    def get(self, request, pk):
        try:
            run = SchedulerRun.objects.get(pk=pk)
        except SchedulerRun.DoesNotExist:
            return Response({"error": "Not found"}, status=status.HTTP_404_NOT_FOUND)
        return Response(SchedulerRunDetailSerializer(run).data)
