# Scheduling

## Capacity model

* The service runs `capacity` identical units, and each unit serves
  `CAPACITY_PER_UNIT = 10` points of every resource.
* Demand comes straight from the trace (0–100 per resource).
* Utilisation = demand / (capacity × 10) × 100.

Two service measures come out of this:

* **Unmet demand (SLA violation):** demand > capacity on any resource, i.e.
  utilisation > 100%.
* **Overload:** utilisation above 80% (CPU, memory) or 85% (network, disk).

## Shared logic — `model/scheduler_base.py`

All schedulers share:

```text
units = ceil( max_r planned_demand_r / (10 × target_util) ),  clipped to [1, 30]
decision = max(recommendations over the last 30 min)   # scale-down stabilisation
```

They differ only in `planned_demand`:

| Class | File | Plans for |
|---|---|---|
| `ReactiveScheduler` | `reactive_scheduler.py` | the demand just observed |
| `PredictiveScheduler` | `predictive_scheduler.py` | `max(forecast[delay:])`: the forecast peak over the steps the decision covers |
| `OracleScheduler` | `oracle_scheduler.py` | the true future demand over the same steps |

### PredictiveScheduler options

| Option | Effect |
|---|---|
| `model_type` | Which forecaster to use. Default: the proposed CNN-BiLSTM (`model.training.selected_model()`). |
| `forecast_fn(history, t)` | Plug in precomputed forecasts. The experiments use this; the numbers are the same. |
| `margin_quantile=0.9` | **Adaptive margin.** Keeps the last 24 h of its own forecast errors and adds their 90th percentile of under-prediction, per horizon and resource. Only errors already observed are used. |
| `anomaly_detector`, `anomaly_headroom=0.1` | Lowers the target by 10% on steps the detector flags. |

## Simulator — `model/simulation.py`

```python
simulate(demand, scheduler, start, end) -> MetricsCollector
```

Each step *t*:

1. Pending scale-ups whose start-up delay has passed become active.
2. The step is measured: utilisation, overload, unmet demand, cost = capacity.
3. The scheduler observes `demand[t]` and recommends a capacity.
4. A larger recommendation becomes active at `t + 1 + provisioning_delay`; a
   smaller one applies from `t + 1`.

**Warm-up:** the 64 rows before `start` are observed and acted on but not
measured, so histories and error statistics are primed. Every scheduler starts
sized for the last warm-up demand.

## Summary fields — `model/metrics_collector.py`

| Field | Meaning |
|---|---|
| `sla_violations`, `sla_violation_rate` | unmet demand (count, % of steps) |
| `overload_*`, `overload_rate` | utilisation above threshold, per resource and in total |
| `avg_capacity`, `total_cost` | average units, sum of units |
| `scale_up_count`, `scale_down_count` | number of capacity changes |
| `avg_cpu`, `avg_memory`, `avg_network`, `avg_disk` | average utilisation, capped at 100 |

## Experiments — `model/experiments.py`, `scripts/run_experiments.py`

For every VM's test segment the experiment runs:

* each **start-up delay**: 5 and 15 min
* each **target utilisation**: 50–90%
* these **schedulers**: reactive, oracle, predictive with each model (with and
  without the margin), and the anomaly-headroom ablation

It then aggregates across VMs: means, bootstrap CIs, paired Wilcoxon tests
(Holm), unmet demand at equal cost, and the share of the reactive → oracle gap
that is closed. See [methodology.md](methodology.md).

## Quick comparison

```bash
python model/evaluate.py   # reactive vs predictive vs oracle on one test slice
```
