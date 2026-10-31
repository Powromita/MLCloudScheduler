"""backend/ml_model/models.py — training runs, model comparisons, validation runs."""
from django.db import models


class ModelTrainingRun(models.Model):
    MODEL_TYPES = [
        ("nlinear",  "NLinear (linear baseline)"),
        ("gbr",      "GBR (baseline)"),
        ("lstm",     "CNN-BiLSTM (proposed)"),
        ("arima",    "ARIMA (baseline)"),
        ("combined", "Adaptive ensemble (CNN-BiLSTM + GBR)"),
    ]
    STATUS_CHOICES = [
        ("running",   "Running"),
        ("completed", "Completed"),
        ("failed",    "Failed"),
    ]
    model_type  = models.CharField(max_length=32, choices=MODEL_TYPES)
    status      = models.CharField(max_length=16, choices=STATUS_CHOICES, default="running")
    rmse        = models.FloatField(null=True, blank=True)
    mae         = models.FloatField(null=True, blank=True)
    r2          = models.FloatField(null=True, blank=True)
    accuracy    = models.FloatField(null=True, blank=True)
    extra_info  = models.JSONField(default=dict, blank=True)   # per-resource metrics, training info
    error_msg   = models.TextField(blank=True, default="")
    started_at  = models.DateTimeField(auto_now_add=True)
    finished_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["-started_at"]

    def __str__(self):
        return f"{self.model_type} — {self.status} ({self.started_at:%Y-%m-%d %H:%M})"


class ModelComparisonResult(models.Model):
    """Stores a side-by-side evaluation of all 4 models on the same test series."""
    created_at    = models.DateTimeField(auto_now_add=True)
    series_length = models.IntegerField(default=0)
    pattern       = models.CharField(max_length=32, default="bitbrains_trace")
    seed          = models.IntegerField(default=42)

    # GBR
    gbr_rmse  = models.FloatField(null=True, blank=True)
    gbr_mae   = models.FloatField(null=True, blank=True)
    gbr_r2    = models.FloatField(null=True, blank=True)
    gbr_accuracy = models.FloatField(null=True, blank=True)
    # LSTM
    lstm_rmse = models.FloatField(null=True, blank=True)
    lstm_mae  = models.FloatField(null=True, blank=True)
    lstm_r2   = models.FloatField(null=True, blank=True)
    lstm_accuracy = models.FloatField(null=True, blank=True)
    # ARIMA
    arima_rmse = models.FloatField(null=True, blank=True)
    arima_mae  = models.FloatField(null=True, blank=True)
    arima_r2   = models.FloatField(null=True, blank=True)
    arima_accuracy = models.FloatField(null=True, blank=True)
    # Combined
    combined_rmse = models.FloatField(null=True, blank=True)
    combined_mae  = models.FloatField(null=True, blank=True)
    combined_r2   = models.FloatField(null=True, blank=True)
    combined_accuracy = models.FloatField(null=True, blank=True)

    best_model = models.CharField(max_length=32, default="")
    # Full metrics for every model incl. baselines (per resource, skill, horizon)
    metrics    = models.JSONField(default=dict, blank=True)

    class Meta:
        ordering = ["-created_at"]


class StatisticalValidationRun(models.Model):
    """Multi-VM statistical validation. ``n_runs`` is the number of VMs evaluated;
    the *_mean_r2 columns hold the median CPU R² across VMs."""
    created_at       = models.DateTimeField(auto_now_add=True)
    n_runs           = models.IntegerField(default=20)
    pattern          = models.CharField(max_length=32, default="bitbrains_trace")
    steps            = models.IntegerField(default=300)
    elapsed_seconds  = models.FloatField(null=True, blank=True)
    lstm_win_rate    = models.FloatField(null=True, blank=True)
    lstm_mean_r2     = models.FloatField(null=True, blank=True)
    lstm_std_r2      = models.FloatField(null=True, blank=True)
    gbr_mean_r2      = models.FloatField(null=True, blank=True)
    arima_mean_r2    = models.FloatField(null=True, blank=True)
    combined_mean_r2 = models.FloatField(null=True, blank=True)
    full_results     = models.JSONField(default=dict, blank=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"Validation {self.n_runs} runs ({self.created_at:%Y-%m-%d %H:%M})"
