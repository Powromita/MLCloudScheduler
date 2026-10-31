"""jobs/models.py — long-running work (training, multi-VM validation) run in the background."""

from django.db import models


class Job(models.Model):
    STATUS = [("queued", "Queued"), ("running", "Running"),
              ("completed", "Completed"), ("failed", "Failed")]

    kind        = models.CharField(max_length=40)          # e.g. "train:all", "statistical-validation"
    params      = models.JSONField(default=dict, blank=True)
    status      = models.CharField(max_length=12, choices=STATUS, default="queued")
    progress    = models.CharField(max_length=200, blank=True, default="")
    result      = models.JSONField(default=dict, blank=True)
    error       = models.TextField(blank=True, default="")
    created_at  = models.DateTimeField(auto_now_add=True)
    started_at  = models.DateTimeField(null=True, blank=True)
    finished_at = models.DateTimeField(null=True, blank=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return f"Job {self.pk} {self.kind} [{self.status}]"
