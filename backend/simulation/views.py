"""simulation/views.py"""

import logging
from rest_framework.views import APIView
from rest_framework.response import Response
from rest_framework import status

from .models import WorkloadRun
from .serializers import (WorkloadRunSerializer, WorkloadRunListSerializer,
                           GenerateWorkloadSerializer)
from .services import generate_and_save
from ml_model.constants import WORKLOAD_PATTERN

logger = logging.getLogger(__name__)


class GenerateWorkloadView(APIView):
    """POST /api/simulation/generate/ — save a Bitbrains trace slice."""

    def post(self, request):
        ser = GenerateWorkloadSerializer(data=request.data)
        if not ser.is_valid():
            return Response(ser.errors, status=status.HTTP_400_BAD_REQUEST)
        d = ser.validated_data
        try:
            run = generate_and_save(
                pattern=d["pattern"],
                steps=d["steps"],
                seed=d["seed"],
                label=d.get("label", ""),
            )
            return Response(WorkloadRunSerializer(run).data, status=status.HTTP_201_CREATED)
        except Exception as exc:
            logger.exception("Workload generation failed")
            return Response({"error": str(exc)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)


class WorkloadRunListView(APIView):
    """GET /api/simulation/runs/ — list all workload runs."""

    def get(self, request):
        runs = WorkloadRun.objects.all()[:100]
        return Response(WorkloadRunListSerializer(runs, many=True).data)


class WorkloadRunDetailView(APIView):
    """GET /api/simulation/runs/{pk}/ — full run with datapoints."""

    def get(self, request, pk):
        try:
            run = WorkloadRun.objects.get(pk=pk)
        except WorkloadRun.DoesNotExist:
            return Response({"error": "Not found"}, status=status.HTTP_404_NOT_FOUND)
        return Response(WorkloadRunSerializer(run).data)

    def delete(self, request, pk):
        try:
            run = WorkloadRun.objects.get(pk=pk)
            run.delete()
            return Response(status=status.HTTP_204_NO_CONTENT)
        except WorkloadRun.DoesNotExist:
            return Response({"error": "Not found"}, status=status.HTTP_404_NOT_FOUND)


class DatasetInfoView(APIView):
    """GET /api/simulation/dataset-info/ — trace size, split, training-pool and evaluation VMs."""

    def get(self, request):
        import json
        import os

        from data.bitbrains_loader import TRAIN_VM_INDEX, VM_INDEX, load
        from model.config import CONTEXT_SIZE, FORECAST_HORIZON, RESOURCE_NAMES, STEP_MINUTES
        from model.data_split import split_bounds

        data = load()
        bounds = split_bounds(len(data))
        def read_index(path):
            if not os.path.exists(path):
                return {}
            with open(path) as fh:
                return json.load(fh)

        vms = read_index(VM_INDEX)
        train_vms = read_index(TRAIN_VM_INDEX)
        stats = {
            name: {"mean": round(float(data[:, i].mean()), 2), "max": round(float(data[:, i].max()), 2)}
            for i, name in enumerate(RESOURCE_NAMES)
        }
        return Response({
            "dataset": "Bitbrains GWA-T-12 fastStorage",
            "primary_vm": "193",
            "n_steps": int(len(data)),
            "step_minutes": STEP_MINUTES,
            "split": {k: {"start": a, "end": b, "days": round((b - a) * STEP_MINUTES / 1440, 1)}
                      for k, (a, b) in bounds.items()},
            "context_size": CONTEXT_SIZE,
            "forecast_horizon": FORECAST_HORIZON,
            "resource_stats": stats,
            "evaluation_vms": vms,
            "training_vms": train_vms,
        })


class TracePreviewView(APIView):
    """GET /api/simulation/trace-preview/ — Fetch full trace data without saving to DB."""

    def get(self, request):
        pattern = request.query_params.get("pattern", WORKLOAD_PATTERN)
        steps = int(request.query_params.get("steps", 10000))
        seed = int(request.query_params.get("seed", 0))
        from model.workload_generator import generate_multivariate_records
        try:
            records = generate_multivariate_records(pattern=pattern, steps=steps, seed=seed)
            
            # Subsample to max 500 points to prevent frontend chart lag
            if len(records) > 500:
                stride = len(records) // 500
                records = records[::stride]
            
            return Response(records)
        except Exception as exc:
            return Response({"error": str(exc)}, status=status.HTTP_500_INTERNAL_SERVER_ERROR)
