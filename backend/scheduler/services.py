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
