"""
model/experiments.py
--------------------
Research experiments on held-out data from many VMs.

Design
  * Models are trained once, on the training segment of the primary VM.
  * Every evaluation VM (the primary plus N unseen VMs) is split the same
    way (70 / 10 / 20). Reported numbers use only the *test* segment;
    model selection uses only the *validation* segment.
  * Each VM is one independent sample, so statistics are computed across
    VMs (not across overlapping windows of one trace).

Forecasting: MAE/RMSE/R²/skill for every model and both baselines.
Scheduling:  reactive vs predictive (each model, with and without the
             adaptive margin) vs oracle, for several target utilisations
             and provisioning delays, plus an anomaly-headroom ablation.
Statistics:  mean with 95% bootstrap CI across VMs; paired Wilcoxon
             signed-rank tests with Holm correction.
"""

from __future__ import annotations

import os
import time
import warnings

import numpy as np

from model.config import (ALL_MODELS, CONTEXT_SIZE, FORECAST_HORIZON, FORECAST_MODELS,
                          RESOURCE_NAMES, STEP_MINUTES)
from model.data_split import split_bounds

TARGETS = (0.5, 0.6, 0.7, 0.8, 0.9)
DELAYS = (1, 3)                 # provisioning delay in steps (5 and 15 minutes)
DEFAULT_TARGET = 0.7
DEFAULT_DELAY = 1
ANOMALY_HEADROOM = 0.10
MARGIN_QUANTILE = 0.90
SCHED_METRICS = ("sla_violation_rate", "overload_rate", "avg_capacity",
                 "scale_up_count", "scale_down_count")


# ── statistics helpers ────────────────────────────────────────────────────────
def bootstrap_ci(values, n_boot: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    """Mean and 95% percentile-bootstrap CI."""
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)], dtype=float)
    if len(v) == 0:
        return (float("nan"),) * 3
    if len(v) == 1:
        return float(v[0]), float(v[0]), float(v[0])
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(n_boot, len(v)))].mean(axis=1)
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def wilcoxon_p(a, b) -> float | None:
    """Two-sided paired Wilcoxon signed-rank p-value (None if not computable)."""
    from scipy.stats import wilcoxon

    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    mask = np.isfinite(a) & np.isfinite(b)
    a, b = a[mask], b[mask]
    if len(a) < 5 or np.allclose(a, b):
        return None
    try:
        return float(wilcoxon(a, b, zero_method="zsplit").pvalue)
    except ValueError:
        return None


def holm(pvalues: dict) -> dict:
    """Holm–Bonferroni adjusted p-values (keys preserved; None stays None)."""
    items = sorted(((k, p) for k, p in pvalues.items() if p is not None), key=lambda kv: kv[1])
    m, running, out = len(items), 0.0, {k: None for k in pvalues}
    for rank, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - rank) * p))
        out[k] = running
    return out


def _r(x, nd=4):
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


# ── per-VM work ───────────────────────────────────────────────────────────────
def _lookup(preds: np.ndarray, first_origin: int):
    """forecast_fn for the scheduler: the decision at step t uses origin t+1."""
    def fn(_history, t):
        return preds[t + 1 - first_origin]
    return fn


class _ReplayDetector:
    """Replays anomaly flags computed in one vectorised pass."""

    def __init__(self, flags: np.ndarray):
        self.flags, self.i = flags, 0

    def reset(self):
        self.i = 0

    def detect(self, _obs) -> bool:
        flag = bool(self.flags[self.i]) if self.i < len(self.flags) else False
        self.i += 1
        return flag


def run_vm(vm_id: str, models=ALL_MODELS, targets=TARGETS, delays=DELAYS,
           selected: str = "gbr", segment: str = "test", include_scheduling: bool = True,
           stride: int = 1, single_thread: bool = True) -> dict:
    """Forecast (+ optional scheduling) results for one VM's ``segment``."""
    if single_thread:
        # Parallel workers forecast on the CPU so they don't contend for one GPU.
        os.environ["ML_DEVICE"] = "cpu"
        try:
            import torch
            torch.set_num_threads(1)
        except ImportError:
            pass

    from data.bitbrains_loader import load_vm
    from model.forecast_eval import collect_forecasts, compute_metrics, targets as get_targets
    from model.inference import get_model

    if "gbr" in models and single_thread:
        try:
            get_model("gbr")._model.n_jobs = 1
        except Exception:
            pass

    data = load_vm(vm_id)
    start, end = split_bounds(len(data))[segment]
    H = FORECAST_HORIZON
    order = ["persistence"] + [m for m in models if m != "persistence"]
    order.sort(key=lambda m: {"nlinear": 1, "gbr": 1, "lstm": 2, "arima": 3, "combined": 4}.get(m, 0))

    if include_scheduling:
        # Forecasts for every origin from the warm-up to the end of the segment.
        warm = max(1, start - CONTEXT_SIZE)
        origins = np.arange(warm, end + 1)
    else:
        warm = start
        origins = np.arange(start, end - H + 1, max(1, stride))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        preds = collect_forecasts(data, origins, order)

    # ── forecasting metrics (targets inside the segment) ─────────────────────
    eval_mask = (origins >= start) & (origins + H <= end)
    if include_scheduling and stride > 1:
        eval_mask &= ((origins - start) % stride == 0)
    actual = get_targets(data, origins[eval_mask])
    forecast, horizon_rows = {}, []
    for mt in order:
        p = preds[mt][eval_mask]
        forecast[mt] = compute_metrics(actual, p, preds["persistence"][eval_mask])
        for h in range(H):
            for i, res in enumerate(RESOURCE_NAMES):
                e = p[:, h, i] - actual[:, h, i]
                horizon_rows.append({"vm": vm_id, "model": mt, "horizon": h + 1, "resource": res,
                                     "mae": round(float(np.mean(np.abs(e))), 4),
                                     "rmse": round(float(np.sqrt(np.mean(e ** 2))), 4)})

    # Prediction-interval check for the CNN-BiLSTM's P90 head.
    interval = {}
    if "lstm" in order:
        try:
            from model.inference import predict_batch_quantiles
            q = predict_batch_quantiles("lstm", data, origins[eval_mask])
            if q is not None:
                interval["lstm"] = {
                    "coverage_p90": round(float(np.mean(actual <= q["p90"] + 1e-9)), 4),
                    "coverage_p90_cpu": round(float(np.mean(actual[..., 0] <= q["p90"][..., 0] + 1e-9)), 4),
                }
        except Exception:
            pass

    sched_rows = _schedule(vm_id, data, start, end, warm, preds, order, targets, delays,
                           selected) if include_scheduling else []
    return {
        "vm": vm_id,
        "segment": segment,
        "steps": int(end - start),
        "mean_cpu": round(float(data[start:end, 0].mean()), 2),
        "forecast": forecast,
        "interval": interval,
        "horizon_rows": horizon_rows,
        "scheduling": sched_rows,
    }


def _schedule(vm_id, data, start, end, warm, preds, order, targets, delays, selected):
    from model.anomaly_detector import AnomalyDetector
    from model.oracle_scheduler import OracleScheduler
    from model.predictive_scheduler import PredictiveScheduler
    from model.reactive_scheduler import ReactiveScheduler
    from model.simulation import simulate

    rows = []

    def record(name, target, delay, scheduler):
        s = simulate(data, scheduler, start, end).summary()
        rows.append({"vm": vm_id, "scheduler": name, "target_util": target, "delay": delay,
                     **{k: s[k] for k in SCHED_METRICS}})

    for delay in delays:
        for target in targets:
            kw = {"target_util": target, "provisioning_delay": delay}
            record("reactive", target, delay, ReactiveScheduler(**kw))
            record("oracle", target, delay, OracleScheduler(data, **kw))
            for mt in order:
                fn = _lookup(preds[mt], warm)
                record(f"predictive:{mt}", target, delay,
                       PredictiveScheduler(model_type=mt, forecast_fn=fn, **kw))
                record(f"predictive:{mt}+margin", target, delay,
                       PredictiveScheduler(model_type=mt, forecast_fn=fn,
                                           margin_quantile=MARGIN_QUANTILE, **kw))

    # Ablation: anomaly headroom on the selected model at the default target.
    det = AnomalyDetector()
    if det.load() and selected in preds:
        flags = det.flags_batch(data[max(0, start - CONTEXT_SIZE):end])["is_anomaly"]
        for delay in delays:
            record(f"predictive:{selected}+margin+anomaly", DEFAULT_TARGET, delay,
                   PredictiveScheduler(model_type=selected, forecast_fn=_lookup(preds[selected], warm),
                                       anomaly_detector=_ReplayDetector(flags),
                                       anomaly_headroom=ANOMALY_HEADROOM,
                                       margin_quantile=MARGIN_QUANTILE,
                                       target_util=DEFAULT_TARGET, provisioning_delay=delay))
    return rows


# ── aggregation ───────────────────────────────────────────────────────────────
def _summarise_forecast(results, models) -> dict:
    fsum, p_raw = {}, {}
    base = [r["forecast"]["persistence"]["mae"] for r in results]
    for mt in models:
        maes = [r["forecast"][mt]["mae"] for r in results]
        skills = [r["forecast"][mt].get("skill") for r in results]
        cpu_r2 = [r["forecast"][mt].get("cpu_r2") for r in results]
        mean, lo, hi = bootstrap_ci(maes)
        s_mean, s_lo, s_hi = bootstrap_ci(skills)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            r2_med = np.nanmedian([x if x is not None else np.nan for x in cpu_r2])
        fsum[mt] = {
            "mae_mean": _r(mean), "mae_ci95": [_r(lo), _r(hi)],
            "rmse_mean": _r(np.mean([r["forecast"][mt]["rmse"] for r in results])),
            "skill_mean": _r(s_mean), "skill_ci95": [_r(s_lo), _r(s_hi)],
            "cpu_r2_median": _r(r2_med),
            "accuracy_mean": _r(np.mean([r["forecast"][mt]["accuracy"] for r in results])),
            "mae_by_resource": {res: _r(np.mean([r["forecast"][mt][f"{res}_mae"] for r in results]))
                                for res in RESOURCE_NAMES},
            "horizon_mae": [_r(np.mean([r["forecast"][mt]["horizon_mae"][h] for r in results]))
                            for h in range(FORECAST_HORIZON)],
            "beats_persistence_vms": int(sum(m < b for m, b in zip(maes, base))),
        }
        if mt != "persistence":
            p_raw[mt] = wilcoxon_p(maes, base)
    p_adj = holm(p_raw)
    for mt in models:
        fsum[mt]["p_vs_persistence"] = _r(p_raw.get(mt), 6)
        fsum[mt]["p_vs_persistence_holm"] = _r(p_adj.get(mt), 6)
    return fsum


def summarise(results: list[dict], models, selected: str, targets=TARGETS,
              delays=DELAYS) -> dict:
    vms = [r["vm"] for r in results]
    out = {"vms": vms, "forecast": _summarise_forecast(results, models)}
    out["per_vm"] = [{
        "vm": r["vm"], "mean_cpu": r["mean_cpu"],
        "mae": {m: r["forecast"][m]["mae"] for m in r["forecast"]},
        "skill": {m: r["forecast"][m].get("skill") for m in r["forecast"]},
    } for r in results]
    cov = [r.get("interval", {}).get("lstm", {}).get("coverage_p90") for r in results]
    cov = [c for c in cov if c is not None]
    if cov:
        cpu_cov = [r["interval"]["lstm"]["coverage_p90_cpu"] for r in results if r.get("interval", {}).get("lstm")]
        out["interval"] = {"lstm": {"coverage_p90": _r(np.mean(cov)), "coverage_p90_cpu": _r(np.mean(cpu_cov)),
                                    "target": 0.9, "n_vms": len(cov)}}
    rows = [row for r in results for row in r["scheduling"]]
    if not rows:
        return out

    # scheduling[delay][scheduler][target] = {metric: {mean, ci95}}
    sched: dict = {}
    keys = sorted({(row["delay"], row["scheduler"], row["target_util"]) for row in rows})
    for delay, name, target in keys:
        sel = [row for row in rows if row["delay"] == delay and row["scheduler"] == name
               and row["target_util"] == target]
        entry = {"n_vms": len(sel)}
        for metric in SCHED_METRICS:
            m, lo, hi = bootstrap_ci([row[metric] for row in sel])
            entry[metric] = {"mean": _r(m), "ci95": [_r(lo), _r(hi)]}
        sched.setdefault(str(delay), {}).setdefault(name, {})[str(target)] = entry
    out["scheduling"] = sched

    def per_vm(name, target, delay, metric):
        lookup = {row["vm"]: row[metric] for row in rows if row["scheduler"] == name
                  and row["target_util"] == target and row["delay"] == delay}
        return np.array([lookup.get(vm, np.nan) for vm in vms], dtype=float)

    # Paired tests across VMs, Holm-corrected together.
    comparisons = [
        (f"predictive:{selected}", "reactive"),
        (f"predictive:{selected}+margin", "reactive"),
        (f"predictive:{selected}+margin", "predictive:persistence+margin"),
    ]
    tests, pvals = {}, {}
    for delay in delays:
        for target in targets:
            for a_name, b_name in comparisons:
                for metric in ("sla_violation_rate", "avg_capacity"):
                    a, b = per_vm(a_name, target, delay, metric), per_vm(b_name, target, delay, metric)
                    if np.all(np.isnan(a)) or np.all(np.isnan(b)):
                        continue
                    key = f"{a_name} vs {b_name} | delay={delay} target={target} | {metric}"
                    pvals[key] = wilcoxon_p(a, b)
                    tests[key] = {"a": a_name, "b": b_name, "delay": delay, "target_util": target,
                                  "metric": metric, "mean_a": _r(np.nanmean(a)),
                                  "mean_b": _r(np.nanmean(b)), "mean_diff": _r(np.nanmean(a - b)),
                                  "a_lower_vms": int(np.nansum(a < b)),
                                  "b_lower_vms": int(np.nansum(a > b))}
    adj = holm(pvals)
    for key in tests:
        tests[key]["p"] = _r(pvals[key], 6)
        tests[key]["p_holm"] = _r(adj[key], 6)
    out["tests"] = tests

    # Share of the reactive → oracle gap in unmet demand that is closed.
    gap: dict = {}
    for delay in delays:
        for name in (f"predictive:{selected}", f"predictive:{selected}+margin",
                     "predictive:persistence+margin"):
            for target in targets:
                r_ = np.nanmean(per_vm("reactive", target, delay, "sla_violation_rate"))
                p_ = np.nanmean(per_vm(name, target, delay, "sla_violation_rate"))
                o_ = np.nanmean(per_vm("oracle", target, delay, "sla_violation_rate"))
                gap.setdefault(str(delay), {}).setdefault(name, {})[str(target)] = (
                    _r((r_ - p_) / (r_ - o_)) if r_ - o_ > 1e-9 else None)
    out["unmet_gap_closed"] = gap

    # Equal-cost comparison: each scheduler's unmet demand interpolated at the
    # reactive scheduler's capacity for every target (removes the "just buy
    # more capacity" effect).
    eq: dict = {}
    for delay in delays:
        ref = sched[str(delay)]["reactive"]
        for name, by_t in sched[str(delay)].items():
            if len(by_t) < 2 or name == "reactive":
                continue
            ts = sorted(by_t, key=float)
            caps = np.array([by_t[t]["avg_capacity"]["mean"] for t in ts])
            unmet = np.array([by_t[t]["sla_violation_rate"]["mean"] for t in ts])
            o = np.argsort(caps)
            row = {}
            for t, e in ref.items():
                c = e["avg_capacity"]["mean"]
                inside = caps.min() <= c <= caps.max()
                row[t] = {"capacity": c, "reactive_unmet": e["sla_violation_rate"]["mean"],
                          "unmet_at_equal_capacity":
                              _r(np.interp(c, caps[o], unmet[o])) if inside else None}
            eq.setdefault(str(delay), {})[name] = row
    out["equal_cost"] = eq
    return out


def run_all(vm_ids: list[str], models=ALL_MODELS, targets=TARGETS, delays=DELAYS,
            selected: str = "gbr", n_jobs: int = 1, verbose: bool = True,
            segment: str = "test", include_scheduling: bool = True,
            stride: int = 1) -> tuple[list[dict], dict]:
    t0 = time.time()
    kwargs = dict(models=models, targets=targets, delays=delays, selected=selected,
                  segment=segment, include_scheduling=include_scheduling, stride=stride)
    if n_jobs == 1:
        results = []
        for vm in vm_ids:
            results.append(run_vm(vm, single_thread=False, **kwargs))
            if verbose:
                f = results[-1]["forecast"]
                print(f"  ✓ VM {vm:>8}  " + "  ".join(f"{m}={f[m]['mae']:.2f}" for m in f))
    else:
        from joblib import Parallel, delayed
        results = Parallel(n_jobs=n_jobs, verbose=10 if verbose else 0)(
            delayed(run_vm)(vm, **kwargs) for vm in vm_ids)
    summary = summarise(results, models, selected, targets, delays)
    summary["meta"] = {
        "n_vms": len(vm_ids),
        "models": list(models),
        "selected_model": selected,
        "segment": segment,
        "targets": list(targets),
        "delays": list(delays),
        "delay_minutes": [d * STEP_MINUTES for d in delays],
        "default_target": DEFAULT_TARGET,
        "default_delay": DEFAULT_DELAY,
        "anomaly_headroom": ANOMALY_HEADROOM,
        "margin_quantile": MARGIN_QUANTILE,
        "forecast_horizon": FORECAST_HORIZON,
        "step_minutes": STEP_MINUTES,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    return results, summary


def select_model_on_validation(vm_ids: list[str], models=FORECAST_MODELS, stride: int = 3,
                               n_jobs: int = 1) -> tuple[str, dict]:
    """Pick the learned model with the lowest mean *validation* MAE across VMs."""
    _, summary = run_all(vm_ids, models=["persistence", *models], segment="val",
                         include_scheduling=False, stride=stride, n_jobs=n_jobs, verbose=False)
    maes = {m: summary["forecast"][m]["mae_mean"] for m in models}
    return min(maes, key=maes.get), summary["forecast"]
