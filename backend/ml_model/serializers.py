"""backend/ml_model/serializers.py"""
from rest_framework import serializers

from .constants import ALL_MODELS, MODEL_NAMES
from .models import ModelComparisonResult, ModelTrainingRun


class ModelTrainingRunSerializer(serializers.ModelSerializer):
    class Meta:
        model = ModelTrainingRun
        fields = "__all__"


class ModelComparisonResultSerializer(serializers.ModelSerializer):
    class Meta:
        model = ModelComparisonResult
        fields = "__all__"


class TrainRequestSerializer(serializers.Serializer):
    model_type = serializers.ChoiceField(choices=list(MODEL_NAMES) + ["all"], default="gbr")


class PredictRequestSerializer(serializers.Serializer):
    """``history``: CPU values, or rows of [cpu, memory, network, disk] (oldest first)."""
    history = serializers.JSONField()
    model_type = serializers.ChoiceField(choices=list(ALL_MODELS), default="gbr")

    def validate_history(self, value):
        if not isinstance(value, list) or len(value) < 10:
            raise serializers.ValidationError("Provide at least 10 history values.")
        for row in value:
            ok = isinstance(row, (int, float)) or (
                isinstance(row, list) and len(row) == 4
                and all(isinstance(v, (int, float)) for v in row))
            if not ok:
                raise serializers.ValidationError(
                    "Each entry must be a number or a [cpu, memory, network, disk] row.")
        return value


class CompareRequestSerializer(serializers.Serializer):
    pattern = serializers.ChoiceField(choices=["bitbrains_trace"], default="bitbrains_trace")
    steps = serializers.IntegerField(min_value=50, max_value=1000, default=300)
    seed = serializers.IntegerField(min_value=0, max_value=100000, default=0)


class ValidationRequestSerializer(serializers.Serializer):
    n_vms = serializers.IntegerField(min_value=0, max_value=50, default=10)
    stride = serializers.IntegerField(min_value=1, max_value=12, default=3)


class ExplainRequestSerializer(serializers.Serializer):
    seed = serializers.IntegerField(min_value=0, max_value=100000, default=0)
