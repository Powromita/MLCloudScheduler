"""scheduler/services.py — run schedulers on the held-out test period and save results.

All runs use the shared simulator in ``model/simulation.py`` (the same code
the offline experiments use), on a slice of the *test* segment of the trace.
The slice is preceded by recent history that the scheduler only observes.
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from model.anomaly_detector import AnomalyDetector
from model.oracle_scheduler import OracleScheduler
from model.predictive_scheduler import PredictiveScheduler
from model.reactive_scheduler import ReactiveScheduler
from model.simulation import simulate
from model.training import selected_model
from model.workload_generator import test_slice_with_context

from simulation.models import WorkloadRun

from .models import SchedulerAction, SchedulerRun

DEFAULT_TARGET = 0.7
MARGIN_QUANTILE = 0.9


def _anomaly_logger(pattern: str, scheduler_type: str, start: int, entries: list):
    """Return an ``on_step`` hook that logs anomaly checks on the raw demand."""
    det = AnomalyDetector()
    if not det.load():
        return None
    det.reset()

    def on_step(t, demand, _capacity):
        flags = det.check(demand)
        entries.append({
            "time_step": t - start,
            "cpu_usage": float(demand[0]),
            "memory_usage": float(demand[1]),
            "network_io": float(demand[2]),
            "disk_io": float(demand[3]),
            "is_anomaly": flags["is_anomaly"],
            "z_score_flag": flags["z_score_flag"],
            "iforest_flag": flags["iforest_flag"],
            "pattern": pattern,
            "scheduler_type": scheduler_type,
        })
    return on_step


def _build(scheduler_type: str, data, target_util: float, model_type: str | None,
           use_margin: bool):
    if scheduler_type == "reactive":
        return ReactiveScheduler(target_util=target_util), ""
    if scheduler_type == "oracle":
        return OracleScheduler(data, target_util=target_util), ""
    model_type = model_type or selected_model()
    return PredictiveScheduler(
        model_type=model_type,
        margin_quantile=MARGIN_QUANTILE if use_margin else None,
        target_util=target_util,
    ), model_type


def run_scheduler(scheduler_type: str, pattern: str, steps: int, seed: int,
                  target_util: float = DEFAULT_TARGET, model_type: str | None = None,
                  use_margin: bool = True, workload_run: WorkloadRun | None = None,
                  log_anomalies: bool = True) -> SchedulerRun:
    """Simulate one scheduler on ``steps`` test-period steps starting at offset ``seed``."""
    data, warmup = test_slice_with_context(steps=steps, offset=seed)
    scheduler, forecast_model = _build(scheduler_type, data, target_util, model_type, use_margin)

    anomaly_entries: list = []
    on_step = (_anomaly_logger(pattern, scheduler_type, warmup, anomaly_entries)
               if log_anomalies and scheduler_type == "predictive" else None)
    collector = simulate(data, scheduler, start=warmup, on_step=on_step)
    summary = collector.summary()

    run = SchedulerRun.objects.create(
        workload_run=workload_run,
        scheduler_type=scheduler_type,
        pattern=pattern,
        steps=summary["total_steps"],
        seed=seed,
        target_util=target_util,
        forecast_model=forecast_model,
        use_margin=bool(use_margin and scheduler_type == "predictive"),
        overload_events=summary["overload_events"],
        overload_rate=summary["overload_rate"],
        sla_violations=summary["sla_violations"],
        sla_violation_rate=summary["sla_violation_rate"],
        avg_cpu=summary["avg_cpu"],
        avg_memory=summary["avg_memory"],
        avg_network=summary["avg_network"],
        avg_disk=summary["avg_disk"],
        avg_capacity=summary["avg_capacity"],
        total_cost=summary["total_cost"],
        scale_up_count=summary["scale_up_count"],
        scale_down_count=summary["scale_down_count"],
        overload_cpu_count=summary["overload_cpu"],
        overload_memory_count=summary["overload_memory"],
        overload_network_count=summary["overload_network"],
        overload_disk_count=summary["overload_disk"],
    )

    df = collector.to_dataframe()
    SchedulerAction.objects.bulk_create([
        SchedulerAction(
            run=run,
            time_step=int(row.time_step),
            workload=float(row.workload),
            capacity=int(row.capacity),
            cpu_usage=float(row.cpu_usage),
            memory_usage=float(row.memory_usage),
            network_io=float(row.network_io),
            disk_io=float(row.disk_io),
            overloaded=bool(row.overload_any),
            action=row.action,
            trigger_resource=str(row.trigger_resource),
        )
        for row in df.itertuples()
    ])

    if anomaly_entries:
        from anomaly.models import AnomalyLogEntry
        AnomalyLogEntry.objects.bulk_create([AnomalyLogEntry(**e) for e in anomaly_entries])

    return run


def run_reactive(pattern: str, steps: int, seed: int, workload_run: WorkloadRun | None = None,
                 target_util: float = DEFAULT_TARGET, **_) -> SchedulerRun:
    return run_scheduler("reactive", pattern, steps, seed, target_util=target_util,
                         workload_run=workload_run)


def run_predictive(pattern: str, steps: int, seed: int, workload_run: WorkloadRun | None = None,
                   target_util: float = DEFAULT_TARGET, model_type: str | None = None,
                   use_margin: bool = True) -> SchedulerRun:
    return run_scheduler("predictive", pattern, steps, seed, target_util=target_util,
                         model_type=model_type, use_margin=use_margin, workload_run=workload_run)


def run_oracle(pattern: str, steps: int, seed: int, target_util: float = DEFAULT_TARGET,
               **_) -> SchedulerRun:
    return run_scheduler("oracle", pattern, steps, seed, target_util=target_util)


def run_comparison(pattern: str, steps: int, seed: int, **kwargs) -> dict:
    """Run reactive and predictive on the same slice and return both ids."""
    r_run = run_reactive(pattern=pattern, steps=steps, seed=seed,
                         target_util=kwargs.get("target_util", DEFAULT_TARGET))
    p_run = run_predictive(pattern=pattern, steps=steps, seed=seed, **kwargs)
    return {"reactive_id": r_run.pk, "predictive_id": p_run.pk}


# ── What-if simulator ─────────────────────────────────────────────────────────
WHAT_IF_MAX_STEPS = 288          # one day of 5-minute steps
RESOURCE_KEYS = ("cpu", "memory", "network", "disk")


def _demand_matrix(series: dict) -> "np.ndarray":
    """{cpu: [...], memory: [...], ...} -> (N, 4); shorter series repeat their last value."""
    import numpy as np
    cols = [list(series.get(k) or [0.0]) for k in RESOURCE_KEYS]
    n = max(len(c) for c in cols)
    cols = [c + [c[-1]] * (n - len(c)) for c in cols]
    return np.clip(np.array(cols, dtype=float).T, 0.0, 100.0)


def run_what_if(demand: dict, warmup: int = 0, target_util: float = DEFAULT_TARGET,
                delay_steps: int = 1, model_type: str | None = None,
                use_margin: bool = True, include_oracle: bool = True) -> dict:
    """Run reactive, predictive (and oracle) schedulers on user-supplied demand.

    ``demand`` holds the four resources on a 0–100 scale. The first ``warmup``
    rows are history the schedulers only observe; if there are fewer than the
    model's context, the first row is repeated in front. Nothing is stored.
    """
    import numpy as np
    from model.config import CONTEXT_SIZE
    from model.inference import predict_array
    from model.metrics_collector import CAPACITY_PER_UNIT

    data = _demand_matrix(demand)
    warmup = int(min(max(warmup, 0), len(data) - 1))
    if warmup < CONTEXT_SIZE:
        data = np.vstack([np.repeat(data[:1], CONTEXT_SIZE - warmup, axis=0), data])
        warmup = CONTEXT_SIZE
    data = data[: warmup + WHAT_IF_MAX_STEPS]
    measured = data[warmup:]

    model_type = model_type or selected_model()
    forecasts: dict[int, np.ndarray] = {}

    def forecast_fn(history, t):
        fc = predict_array(model_type, history)
        if t is not None:
            forecasts[int(t)] = fc
        return fc

    common = dict(target_util=target_util, provisioning_delay=int(delay_steps))
    schedulers = {
        "reactive": ReactiveScheduler(**common),
        "predictive": PredictiveScheduler(model_type=model_type, forecast_fn=forecast_fn,
                                          margin_quantile=MARGIN_QUANTILE if use_margin else None,
                                          **common),
    }
    if include_oracle:
        schedulers["oracle"] = OracleScheduler(data, **common)

    out = {}
    for name, sched in schedulers.items():
        df = simulate(data, sched, start=warmup).to_dataframe()
        cap = df["capacity"].to_numpy(dtype=int)
        unmet = measured > (cap[:, None] * CAPACITY_PER_UNIT)
        any_unmet = unmet.any(axis=1)
        out[name] = {
            "capacity": cap.tolist(),
            "capacity_points": (cap * CAPACITY_PER_UNIT).tolist(),
            "unmet_steps": int(any_unmet.sum()),
            "unmet_rate": round(float(any_unmet.mean() * 100), 2),
            "unmet_by_resource": {k: int(unmet[:, i].sum()) for i, k in enumerate(RESOURCE_KEYS)},
            "avg_capacity": round(float(cap.mean()), 3),
            "scale_ups": int((np.diff(cap) > 0).sum()),
        }

    # Forecast made 5 minutes earlier for each measured step (the model's raw P50).
    fc_line = {k: [] for k in RESOURCE_KEYS}
    for s in range(len(measured)):
        fc = forecasts.get(warmup + s - 1)
        for i, k in enumerate(RESOURCE_KEYS):
            fc_line[k].append(None if fc is None else round(float(fc[0, i]), 3))
    mae = {k: round(float(np.nanmean(np.abs(np.array([np.nan if v is None else v for v in fc_line[k]])
                                                    - measured[:, i]))), 3)
           for i, k in enumerate(RESOURCE_KEYS)}
    # Baseline: "next value = last value" (persistence), on the same steps.
    prev = np.vstack([data[warmup - 1:warmup], measured[:-1]])
    persistence_mae = {k: round(float(np.mean(np.abs(prev[:, i] - measured[:, i]))), 3)
                       for i, k in enumerate(RESOURCE_KEYS)}

    return {
        "steps": int(len(measured)),
        "warmup": int(warmup),
        "model": model_type,
        "use_margin": bool(use_margin),
        "target_util": float(target_util),
        "delay_minutes": int(delay_steps) * 5,
        "capacity_per_unit": CAPACITY_PER_UNIT,
        "demand": {k: [round(float(v), 3) for v in measured[:, i]] for i, k in enumerate(RESOURCE_KEYS)},
        "history": {k: [round(float(v), 3) for v in data[warmup - CONTEXT_SIZE:warmup, i]]
                    for i, k in enumerate(RESOURCE_KEYS)},
        "forecast": fc_line,
        "forecast_mae": mae,
        "persistence_mae": persistence_mae,
        "schedulers": out,
    }


def real_test_slice(vm_id: str = "primary", offset: int = 0, steps: int = 144) -> dict:
    """Held-out test period of one evaluation VM, with the 64 steps before it as history.

    VM 193 ("primary") and the 30 evaluation VMs are the machines the paper
    reports on; the 30 evaluation VMs were never used in training.
    """
    from data.bitbrains_loader import list_vms, load_vm
    from model.config import CONTEXT_SIZE
    from model.data_split import split_bounds

    vms = ["primary"] + list_vms()
    if vm_id not in vms:
        raise ValueError(f"Unknown VM {vm_id!r}")
    data = load_vm(vm_id)
    lo, hi = split_bounds(len(data))["test"]
    steps = int(min(max(steps, 12), WHAT_IF_MAX_STEPS, hi - lo))
    start = lo + int(min(max(offset, 0), hi - lo - steps))
    begin = max(0, start - CONTEXT_SIZE)
    block = data[begin:start + steps]
    return {
        "vm_id": vm_id,
        "seen_in_training": vm_id == "primary",
        "offset": start - lo,
        "test_steps": hi - lo,
        "warmup": start - begin,
        "demand": {k: [round(float(x), 3) for x in block[:, i]] for i, k in enumerate(RESOURCE_KEYS)},
        "vms": vms,
    }
