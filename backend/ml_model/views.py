"""backend/ml_model/views.py — ML API views."""

import json
import os

from django.http import FileResponse, Http404
from rest_framework import status
from rest_framework.response import Response
from rest_framework.views import APIView

from .constants import WORKLOAD_PATTERN
from .models import ModelComparisonResult, ModelTrainingRun, StatisticalValidationRun
from .serializers import (CompareRequestSerializer, ExplainRequestSerializer,
                          ModelComparisonResultSerializer, ModelTrainingRunSerializer,
                          PredictRequestSerializer, TrainRequestSerializer,
                          ValidationRequestSerializer)
from .services import (compare_all_models, get_model_status, run_inference, run_inference_all,
                       trigger_train_all, trigger_training)

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXPERIMENT_DIR = os.path.join(_ROOT, "outputs", "experiments")
FIGURES = ("fig_pareto.png", "fig_mae_by_horizon.png", "fig_skill_by_vm.png")


def _start_job(kind: str, fn, **kwargs):
    """Start a background job; 202 with its id, or 409 if one is running."""
    from jobs.runner import JobBusy, submit
    from jobs.serializers import JobSerializer

    try:
        job = submit(kind, fn, **kwargs)
    except JobBusy as busy:
        return Response({"error": str(busy), "job": JobSerializer(busy.job).data},
                        status=status.HTTP_409_CONFLICT)
    return Response({"job_id": job.pk, "status": job.status, "job": JobSerializer(job).data},
                    status=status.HTTP_202_ACCEPTED)


def _train_job(model_type: str, progress):
    if model_type == "all":
        progress("Training every model on the multi-VM pool (about 1 hour)")
        records = trigger_train_all()
    else:
        progress(f"Training {model_type}")
        records = [trigger_training(model_type)]
    return {"runs": ModelTrainingRunSerializer(records, many=True).data}


def _validation_job(n_vms: int, stride: int, progress):
    from .statistical_validation import median_cpu_r2, run_statistical_validation

    progress(f"Evaluating the training VM + {n_vms} unseen VMs")
    results = run_statistical_validation(n_vms=n_vms, stride=stride)
    record = StatisticalValidationRun.objects.create(
        n_runs=results["n_vms"], pattern=WORKLOAD_PATTERN, steps=stride,
        elapsed_seconds=results["elapsed_seconds"],
        lstm_win_rate=results["win_rates"].get("lstm"),
        lstm_mean_r2=median_cpu_r2(results, "lstm"), gbr_mean_r2=median_cpu_r2(results, "gbr"),
        arima_mean_r2=median_cpu_r2(results, "arima"),
        combined_mean_r2=median_cpu_r2(results, "combined"), full_results=results,
    )
    results["id"] = record.id
    return results


class TrainView(APIView):
    """POST /api/ml/train/ — start training one model or all ("all") as a background job (202)."""

    def post(self, request):
        ser = TrainRequestSerializer(data=request.data)
        if not ser.is_valid():
            return Response(ser.errors, status=status.HTTP_400_BAD_REQUEST)
        mt = ser.validated_data["model_type"]
        return _start_job(f"train:{mt}", _train_job, model_type=mt)


class ModelStatusView(APIView):
    """GET /api/ml/status/ — readiness + test-segment metrics for every model."""

    def get(self, request):
        return Response(get_model_status())


class ModelHistoryView(APIView):
    """GET /api/ml/history/ — training run records."""

    def get(self, request):
        mt = request.query_params.get("model_type")
        qs = ModelTrainingRun.objects.all()
        if mt:
            qs = qs.filter(model_type=mt)
        return Response(ModelTrainingRunSerializer(qs, many=True).data)


class PredictView(APIView):
    """POST /api/ml/predict/ — one model's 5-step forecast."""

    def post(self, request):
        ser = PredictRequestSerializer(data=request.data)
        if not ser.is_valid():
            return Response(ser.errors, status=status.HTTP_400_BAD_REQUEST)
        result = run_inference(**ser.validated_data)
        if "error" in result:
            return Response(result, status=status.HTTP_400_BAD_REQUEST)
        return Response(result)


class PredictAllView(APIView):
    """POST /api/ml/predict-all/ — every model's forecast in one call."""

    def post(self, request):
        history = request.data.get("history")
        if not history or len(history) < 10:
            return Response({"error": "Provide at least 10 history values."}, status=400)
        return Response(run_inference_all(history))


class ModelCompareView(APIView):
    """POST — evaluate every model on a test-period slice. GET — saved comparisons."""

    def get(self, request):
        qs = ModelComparisonResult.objects.all()
        return Response(ModelComparisonResultSerializer(qs, many=True).data)

    def post(self, request):
        ser = CompareRequestSerializer(data=request.data)
        if not ser.is_valid():
            return Response(ser.errors, status=status.HTTP_400_BAD_REQUEST)
        d = ser.validated_data
        result = compare_all_models(pattern=d["pattern"], steps=d["steps"], seed=d["seed"])
        return Response(result, status=status.HTTP_201_CREATED)


class StatisticalValidationView(APIView):
    """POST — multi-VM validation (forecasting). GET — previous runs."""

    def get(self, request):
        data = []
        for run in StatisticalValidationRun.objects.all()[:10]:
            data.append({
                "id": run.id,
                "n_vms": run.n_runs,
                "elapsed_seconds": run.elapsed_seconds,
                "created_at": run.created_at.isoformat() if run.created_at else None,
                "full_results": run.full_results,
            })
        return Response(data)

    def post(self, request):
        ser = ValidationRequestSerializer(data=request.data)
        if not ser.is_valid():
            return Response(ser.errors, status=status.HTTP_400_BAD_REQUEST)
        d = ser.validated_data
        return _start_job("statistical-validation", _validation_job,
                          n_vms=d["n_vms"], stride=d["stride"])


class ExperimentResultsView(APIView):
    """GET /api/ml/experiment-results/ — summary written by scripts/run_experiments.py."""

    _cache: dict = {}

    def get(self, request):
        path = os.path.join(EXPERIMENT_DIR, "summary.json")
        if not os.path.exists(path):
            return Response({"available": False,
                             "message": "Run `make experiments` to generate the results."})
        ablation = os.path.join(EXPERIMENT_DIR, "ablation.json")
        key = (EXPERIMENT_DIR, os.path.getmtime(path),
               os.path.getmtime(ablation) if os.path.exists(ablation) else None)
        if self._cache.get("key") == key:
            return Response(self._cache["value"])
        summary = self._build(path)
        ExperimentResultsView._cache = {"key": key, "value": summary}
        return Response(summary)

    @staticmethod
    def _build(path):
        with open(path, encoding="utf-8") as fh:
            summary = json.load(fh)
        summary["available"] = True
        ablation_path = os.path.join(EXPERIMENT_DIR, "ablation.json")
        if os.path.exists(ablation_path):
            try:
                with open(ablation_path, encoding="utf-8") as fh:
                    summary["ablation"] = json.load(fh)
            except (OSError, json.JSONDecodeError):
                summary["ablation"] = None
        summary["figures"] = [f for f in FIGURES if os.path.exists(os.path.join(EXPERIMENT_DIR, f))]
        summary["generated_at"] = os.path.getmtime(path)
        return summary


class ExperimentFigureView(APIView):
    """GET /api/ml/experiment-results/figures/<name>/ — a result figure (PNG)."""

    def get(self, request, name):
        if name not in FIGURES:
            raise Http404
        path = os.path.join(EXPERIMENT_DIR, name)
        if not os.path.exists(path):
            raise Http404
        return FileResponse(open(path, "rb"), content_type="image/png")


class ExplainView(APIView):
    """POST /api/ml/explain/ {"seed": offset} — CNN-BiLSTM attention weights for one forecast.

    The forecast is made at the given offset into the test period, from the
    history just before it. Returns 503 if the saved model cannot explain itself.
    """

    def post(self, request):
        ser = ExplainRequestSerializer(data=request.data)
        if not ser.is_valid():
            return Response({"error": "seed must be a non-negative integer", **ser.errors},
                            status=status.HTTP_400_BAD_REQUEST)
        seed = ser.validated_data["seed"]
        try:
            from model.inference import explain_lstm
            from model.workload_generator import test_slice_with_context
            data, warmup = test_slice_with_context(steps=1, offset=seed)
            result = explain_lstm(data[:warmup])
        except (ImportError, AttributeError, FileNotFoundError, RuntimeError) as exc:
            return Response({"error": f"Explanations are not available: {exc}"},
                            status=status.HTTP_503_SERVICE_UNAVAILABLE)
        if result is None:
            return Response({"error": "The saved CNN-BiLSTM does not support explanations yet. Retrain it."},
                            status=status.HTTP_503_SERVICE_UNAVAILABLE)
        result = dict(result)
        result["offset"] = seed
        return Response(result)


class HealthView(APIView):
    """GET /api/health/ — liveness, model readiness, and whether results exist."""

    def get(self, request):
        from model.inference import all_model_statuses

        return Response({
            "status": "ok",
            "models_ready": all_model_statuses(),
            "experiments_available": os.path.exists(os.path.join(EXPERIMENT_DIR, "summary.json")),
        })
