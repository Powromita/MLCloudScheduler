"""scheduler/serializers.py"""

from rest_framework import serializers

from ml_model.constants import ALL_MODELS
from .models import SchedulerAction, SchedulerRun

RUN_FIELDS = [
    "id", "scheduler_type", "pattern", "steps", "seed", "target_util", "forecast_model",
    "use_margin", "overload_events", "overload_rate", "sla_violations", "sla_violation_rate",
    "avg_cpu", "avg_memory", "avg_network", "avg_disk", "avg_capacity", "total_cost",
    "scale_up_count", "scale_down_count", "overload_cpu_count", "overload_memory_count",
    "overload_network_count", "overload_disk_count", "created_at",
]


class SchedulerActionSerializer(serializers.ModelSerializer):
    class Meta:
        model = SchedulerAction
        fields = ["time_step", "workload", "capacity", "cpu_usage", "memory_usage",
                  "network_io", "disk_io", "overloaded", "action", "trigger_resource"]


class SchedulerRunSummarySerializer(serializers.ModelSerializer):
    class Meta:
        model = SchedulerRun
        fields = RUN_FIELDS


class SchedulerRunDetailSerializer(serializers.ModelSerializer):
    actions = SchedulerActionSerializer(many=True, read_only=True)

    class Meta:
        model = SchedulerRun
        fields = RUN_FIELDS + ["actions"]


class RunSchedulerSerializer(serializers.Serializer):
    pattern = serializers.ChoiceField(choices=["bitbrains_trace"], default="bitbrains_trace")
    steps = serializers.IntegerField(min_value=50, max_value=1000, default=200)
    # Start offset (in 5-minute steps) into the held-out test period.
    seed = serializers.IntegerField(min_value=0, max_value=99999, default=0)
    target_util = serializers.FloatField(min_value=0.3, max_value=0.95, default=0.7)
    model_type = serializers.ChoiceField(choices=list(ALL_MODELS), required=False, allow_null=True)
    use_margin = serializers.BooleanField(default=True)
    include_oracle = serializers.BooleanField(default=False)


class WhatIfSerializer(serializers.Serializer):
    """Custom demand for the what-if simulator (values 0–100 per resource)."""
    demand = serializers.DictField(child=serializers.ListField(
        child=serializers.FloatField(min_value=0, max_value=100), min_length=1, max_length=400))
    warmup = serializers.IntegerField(min_value=0, max_value=200, default=0)
    target_util = serializers.FloatField(min_value=0.5, max_value=0.9, default=0.7)
    delay_minutes = serializers.ChoiceField(choices=[5, 15], default=5)
    model_type = serializers.ChoiceField(choices=list(ALL_MODELS), required=False, allow_null=True)
    use_margin = serializers.BooleanField(default=True)
    include_oracle = serializers.BooleanField(default=True)

    def validate_demand(self, value):
        unknown = set(value) - {"cpu", "memory", "network", "disk"}
        if unknown:
            raise serializers.ValidationError(f"Unknown resources: {sorted(unknown)}")
        if not value:
            raise serializers.ValidationError("Give values for at least one resource.")
        n = max(len(v) for v in value.values())
        if n < 12:
            raise serializers.ValidationError("Give at least 12 values (one hour).")
        return value
