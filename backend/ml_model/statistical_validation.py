"""
backend/ml_model/statistical_validation.py
-------------------------------------------
Multi-VM statistical validation of the forecasting models.

Each VM is an independent sample: the models (trained on the primary VM's
training segment) are evaluated on the test segment (last 20%) of the
primary VM and of N unseen VMs. Results are compared with paired Wilcoxon
signed-rank tests across VMs, Holm-corrected.

This replaces the earlier version, which evaluated 20 heavily overlapping
windows of a single trace that lay inside the training data.

For the full study (more VMs, scheduling, figures) run
``python scripts/run_experiments.py``.
"""

import os
import sys
import time

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import numpy as np  # noqa: E402

from model.config import ALL_MODELS  # noqa: E402


def run_statistical_validation(n_vms: int = 10, stride: int = 3) -> dict:
    """Forecast-only validation on the primary VM plus ``n_vms`` unseen VMs."""
    import warnings

    from data.bitbrains_loader import list_vms
    from model.experiments import run_vm, summarise
    from model.inference import model_is_ready

    t0 = time.time()
    models = [m for m in ALL_MODELS if model_is_ready(m)]
    vm_ids = ["primary"] + list_vms()[:max(0, int(n_vms))]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        results = [run_vm(vm, models, include_scheduling=False, stride=stride,
                          single_thread=False) for vm in vm_ids]
        summary = summarise(results, models, selected="", targets=())

    per_vm = []
    for r in results:
        row = {"vm": r["vm"], "mean_cpu": r["mean_cpu"]}
        for mt in models:
            row[f"{mt}_mae"] = r["forecast"][mt]["mae"]
            row[f"{mt}_skill"] = r["forecast"][mt].get("skill")
            row[f"{mt}_cpu_r2"] = r["forecast"][mt].get("cpu_r2")
        learned = [m for m in models if m not in ("persistence", "moving_average")]
        row["winner"] = min(learned, key=lambda m: r["forecast"][m]["mae"]) if learned else None
        per_vm.append(row)

    learned = [m for m in models if m not in ("persistence", "moving_average")]
    wins = {m: sum(1 for row in per_vm if row["winner"] == m) for m in learned}
    return {
        "n_vms": len(vm_ids),
        "vm_ids": vm_ids,
        "stride": stride,
        "models": models,
        "forecast": summary["forecast"],
        "per_vm": per_vm,
        "win_counts": wins,
        "win_rates": {m: round(c / max(len(per_vm), 1), 4) for m, c in wins.items()},
        "elapsed_seconds": round(time.time() - t0, 1),
        "method": ("Models trained once on the primary VM's training segment; each VM's "
                   "last 20% is the test period; one sample per VM; paired Wilcoxon "
                   "signed-rank vs persistence with Holm correction."),
    }


def median_cpu_r2(result: dict, model_type: str):
    vals = [row.get(f"{model_type}_cpu_r2") for row in result.get("per_vm", [])]
    vals = [v for v in vals if v is not None]
    return float(np.median(vals)) if vals else None
