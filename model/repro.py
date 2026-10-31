"""
model/repro.py
--------------
Reproducibility record saved with every training run and experiment:
software versions, hardware, git commit, data fingerprints and seeds. A
paper's numbers can then be traced back to exactly what produced them.
"""

from __future__ import annotations

import hashlib
import os
import platform
import subprocess
from datetime import datetime, timezone

from model.config import REPO_ROOT

PACKAGES = ("numpy", "pandas", "scipy", "sklearn", "statsmodels", "torch", "joblib")


def _version(name: str) -> str | None:
    try:
        module = __import__(name)
        return getattr(module, "__version__", None)
    except ImportError:
        return None


def _git(*args) -> str | None:
    try:
        out = subprocess.run(["git", *args], cwd=REPO_ROOT, capture_output=True, text=True, timeout=5)
        return (out.stdout.strip() or None) if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def file_sha256(path: str, limit_mb: int = 64) -> str | None:
    if not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
            if fh.tell() > limit_mb << 20:
                break
    return h.hexdigest()[:16]


def data_fingerprints() -> dict:
    from data.bitbrains_loader import OUTPUT_PATH, TRAIN_VM_INDEX, VM_INDEX
    return {
        "primary_trace": file_sha256(OUTPUT_PATH),
        "evaluation_vms_index": file_sha256(VM_INDEX),
        "training_vms_index": file_sha256(TRAIN_VM_INDEX),
    }


def record(extra: dict | None = None) -> dict:
    """Everything needed to say what produced a result."""
    try:
        cpu = platform.processor() or platform.machine()
        cores = os.cpu_count()
    except Exception:  # never let bookkeeping break a run
        cpu, cores = None, None
    torch_threads = None
    try:
        import torch
        torch_threads = torch.get_num_threads()
    except ImportError:
        pass
    status = _git("status", "--porcelain")
    rec = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": cpu,
        "cpu_cores": cores,
        "torch_threads": torch_threads,
        "packages": {p: _version(p) for p in PACKAGES},
        "git_commit": _git("rev-parse", "--short", "HEAD"),
        "git_uncommitted_changes": bool(status) if status is not None else None,
        "data": data_fingerprints(),
    }
    if extra:
        rec.update(extra)
    return rec
