"""evaluation/serializers.py"""

from rest_framework import serializers

from ml_model.constants import ALL_MODELS
from .models import EvaluationResult


class EvaluationResultSerializer(serializers.ModelSerializer):
    class Meta:
        model = EvaluationResult
        fields = "__all__"


class RunEvaluationSerializer(serializers.Serializer):
    pattern = serializers.ChoiceField(choices=["bitbrains_trace"], default="bitbrains_trace")
    steps = serializers.IntegerField(min_value=50, max_value=1000, default=200)
    seed = serializers.IntegerField(min_value=0, max_value=99999, default=0)
    target_util = serializers.FloatField(min_value=0.3, max_value=0.95, default=0.7)
    model_type = serializers.ChoiceField(choices=list(ALL_MODELS), required=False, allow_null=True)
    use_margin = serializers.BooleanField(default=True)
