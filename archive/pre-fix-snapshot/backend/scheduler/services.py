"""scheduler/services.py — Phase 2: multi-resource scheduling with anomaly logging."""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(__file__))))

import numpy as np
from model.workload_generator       import generate_multivariate
from model.reactive_scheduler       import ReactiveScheduler
from model.predictive_scheduler     import PredictiveScheduler
from model.metrics_collector        import MetricsCollector, CAPACITY_PER_UNIT
from model.anomaly_detector         import AnomalyDetector

from .models import SchedulerRun, SchedulerAction
from simulation.models import WorkloadRun


def _get_anomaly_detector():
    """Load the trained anomaly detector, or return None if not available."""
    try:
        det = AnomalyDetector()
        if det.load():
            det.reset()
            return det
    except Exception:
        pass
    return None


def _calc_utilization(cpu_raw: float, mem_raw: float, net_raw: float, disk_raw: float,
                      capacity: int) -> tuple[float, float, float, float]:
    cap_units = max(capacity * CAPACITY_PER_UNIT, 1)
    return (
        min(cpu_raw / cap_units * 100.0, 100.0),
        min(mem_raw / cap_units * 100.0, 100.0),
        min(net_raw / cap_units * 100.0, 100.0),
        min(disk_raw / cap_units * 100.0, 100.0),
    )


def _run_and_save(workload_mv: np.ndarray, scheduler, collector: MetricsCollector,
                  scheduler_type: str, pattern: str, seed: int,
                  workload_run: WorkloadRun | None) -> SchedulerRun:
    """
    Run a multi-resource scheduler simulation and persist results.
    """
    scheduler.reset()
    collector.reset()

    # Load anomaly detector for predictive runs
    anomaly_det = None
    if scheduler_type == "predictive":
        anomaly_det = _get_anomaly_detector()

    anomaly_entries = []

    for t in range(len(workload_mv)):
        cpu_raw = float(workload_mv[t, 0])
        mem_raw = float(workload_mv[t, 1])
        net_raw = float(workload_mv[t, 2])
        disk_raw = float(workload_mv[t, 3])
        cpu_pct, mem_pct, net_pct, disk_pct = _calc_utilization(cpu_raw, mem_raw, net_raw, disk_raw, scheduler.capacity)

        # Run anomaly detection on each step (predictive only)
        is_anomaly = False
        z_flag = False
        iso_flag = False
        if anomaly_det is not None:
            obs = np.array([cpu_pct, mem_pct, net_pct, disk_pct])
            # Check z-score and iforest separately for logging
            anomaly_det._history.append(obs.tolist())
            if len(anomaly_det._history) >= anomaly_det.rolling_window:
                recent = np.array(anomaly_det._history[-anomaly_det.rolling_window:])
                means = recent.mean(axis=0)
                stds  = recent.std(axis=0) + 1e-8
                z_scores = np.abs((obs - means) / stds)
                z_flag = bool(np.any(z_scores > anomaly_det.z_threshold))
            if anomaly_det._iso_forest is not None:
                pred = anomaly_det._iso_forest.predict(obs.reshape(1, -1))
                iso_flag = bool(pred[0] == -1)
            is_anomaly = z_flag or iso_flag

            anomaly_entries.append({
                "time_step": t,
                "cpu_usage": cpu_pct,
                "memory_usage": mem_pct,
                "network_io": net_pct,
                "disk_io": disk_pct,
                "is_anomaly": is_anomaly,
                "z_score_flag": z_flag,
                "iforest_flag": iso_flag,
                "pattern": pattern,
                "scheduler_type": scheduler_type,
            })

        if scheduler_type == "reactive":
            capacity = scheduler.decide(cpu_raw, cpu_pct, mem_pct, net_pct, disk_pct)
        else:
            scheduler.observe(cpu_raw, cpu_pct, mem_pct, net_pct, disk_pct)
            capacity = scheduler.decide()
        trigger = scheduler.last_trigger

        collector.record(
            time_step=t,
            workload=cpu_raw,
            capacity=capacity,
            cpu_usage=cpu_pct,
            memory_usage=mem_pct,
            network_io=net_pct,
            disk_io=disk_pct,
            trigger_resource=trigger,
        )

    summary = collector.summary()
    run = SchedulerRun.objects.create(
        workload_run    = workload_run,
        scheduler_type  = scheduler_type,
        pattern         = pattern,
        steps           = len(workload_mv),
        seed            = seed,
        overload_events  = summary["overload_events"],
        overload_rate    = summary["overload_rate"],
        avg_cpu          = summary["avg_cpu"],
        avg_memory       = summary.get("avg_memory", 0.0),
        avg_network      = summary.get("avg_network", 0.0),
        avg_disk         = summary.get("avg_disk", 0.0),
        avg_capacity     = summary["avg_capacity"],
        total_cost       = summary["total_cost"],
        scale_up_count   = summary["scale_up_count"],
        scale_down_count = summary["scale_down_count"],
        overload_cpu_count     = summary.get("overload_cpu", 0),
        overload_memory_count  = summary.get("overload_memory", 0),
        overload_network_count = summary.get("overload_network", 0),
        overload_disk_count    = summary.get("overload_disk", 0),
    )

    df = collector.to_dataframe()
    actions = [
        SchedulerAction(
            run              = run,
            time_step        = int(row.time_step),
            workload         = float(row.workload),
            capacity         = int(row.capacity),
            cpu_usage        = float(row.cpu_usage),
            memory_usage     = float(row.memory_usage),
            network_io       = float(row.network_io),
            disk_io          = float(row.disk_io),
            overloaded       = bool(row.overload_any),
            action           = row.action,
            trigger_resource = str(row.trigger_resource),
        )
        for row in df.itertuples()
    ]
    SchedulerAction.objects.bulk_create(actions)

    # Persist anomaly log entries
    if anomaly_entries:
        from anomaly.models import AnomalyLogEntry
        AnomalyLogEntry.objects.bulk_create([
            AnomalyLogEntry(**entry) for entry in anomaly_entries
        ])

    return run


def run_reactive(pattern: str, steps: int, seed: int,
                 workload_run: WorkloadRun | None = None) -> SchedulerRun:
    workload_mv = generate_multivariate(pattern=pattern, steps=steps, seed=seed)
    scheduler   = ReactiveScheduler()
    collector   = MetricsCollector(scheduler_type="reactive")
    return _run_and_save(workload_mv, scheduler, collector, "reactive", pattern, seed, workload_run)


def run_predictive(pattern: str, steps: int, seed: int,
                   workload_run: WorkloadRun | None = None) -> SchedulerRun:
    workload_mv = generate_multivariate(pattern=pattern, steps=steps, seed=seed)
    scheduler   = PredictiveScheduler(window_size=20, horizon=5)
    collector   = MetricsCollector(scheduler_type="predictive")
    return _run_and_save(workload_mv, scheduler, collector, "predictive", pattern, seed, workload_run)


def run_comparison(pattern: str, steps: int, seed: int) -> dict:
    """Run both schedulers on the same workload and return both results."""
    r_run = run_reactive(pattern=pattern, steps=steps, seed=seed)
    p_run = run_predictive(pattern=pattern, steps=steps, seed=seed)
    return {"reactive_id": r_run.pk, "predictive_id": p_run.pk}
