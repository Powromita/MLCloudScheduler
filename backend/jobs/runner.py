"""
jobs/runner.py — run heavy work outside the HTTP request.

One worker thread, so only one heavy job (training, validation) runs at a time.
The request returns 202 with a job id; the client polls /api/jobs/<id>/.
In tests (settings.JOBS_SYNC) jobs run inline so results are deterministic.
"""

from __future__ import annotations

import logging
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor

from django.conf import settings
from django.db import close_old_connections, connection
from django.utils import timezone

from .models import Job

logger = logging.getLogger(__name__)

_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="jobs")
_lock = threading.Lock()
_active: set[int] = set()          # job ids running in THIS process


class JobBusy(Exception):
    def __init__(self, job: Job):
        super().__init__(f"Job {job.pk} ({job.kind}) is already running")
        self.job = job


def reap_stale() -> int:
    """Jobs marked queued/running that this process is not running = left over from a restart."""
    with _lock:
        active = set(_active)
    stale = Job.objects.filter(status__in=("queued", "running")).exclude(pk__in=active)
    return stale.update(status="failed", error="Server restarted before the job finished.",
                        finished_at=timezone.now())


def running_job() -> Job | None:
    reap_stale()
    return Job.objects.filter(status__in=("queued", "running")).first()


def _run(job_id: int, fn, kwargs: dict):
    close_old_connections()
    job = Job.objects.get(pk=job_id)
    job.status, job.started_at = "running", timezone.now()
    job.save(update_fields=["status", "started_at"])

    def progress(text: str):
        Job.objects.filter(pk=job_id).update(progress=str(text)[:200])

    try:
        result = fn(progress=progress, **kwargs)
        Job.objects.filter(pk=job_id).update(status="completed", result=result or {},
                                             progress="done", finished_at=timezone.now())
    except Exception as exc:  # report, never crash the worker
        logger.exception("Job %s failed", job_id)
        Job.objects.filter(pk=job_id).update(
            status="failed", error=f"{exc}\n\n{traceback.format_exc()[-2000:]}",
            finished_at=timezone.now())
    finally:
        with _lock:
            _active.discard(job_id)
        if not getattr(settings, "JOBS_SYNC", False):
            connection.close()


def submit(kind: str, fn, params: dict | None = None, **kwargs) -> Job:
    """Create a job and run ``fn(progress=…, **kwargs)`` in the background.

    Raises JobBusy if another heavy job is still running.
    """
    current = running_job()
    if current is not None:
        raise JobBusy(current)
    job = Job.objects.create(kind=kind, params=params or kwargs)
    with _lock:
        _active.add(job.pk)
    if getattr(settings, "JOBS_SYNC", False):
        _run(job.pk, fn, kwargs)
        job.refresh_from_db()
    else:
        _executor.submit(_run, job.pk, fn, kwargs)
    return job
