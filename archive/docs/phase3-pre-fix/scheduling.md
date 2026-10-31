# Scheduling Algorithms

Documentation for the reactive and predictive scheduling algorithms
used to compare traditional threshold-based autoscaling with
ML-based proactive resource management.

---

## Overview

The project implements two complementary scheduling strategies for
multi-resource cloud workload management:

| Strategy       | Type      | Decision Basis             | Latency       |
| -------------- | --------- | -------------------------- | ------------- |
| **Reactive**   | Baseline  | Current utilisation         | After overload |
| **Predictive** | ML-based  | 5-step forecast + anomaly   | Before overload |

Both schedulers manage a single "capacity" value (resource units) in the
range `[min_capacity, max_capacity]`, where each unit provides
`CAPACITY_PER_UNIT = 10.0` workload units at 100% utilisation.

---

## Reactive Scheduler

**File:** `model/reactive_scheduler.py`

Mirrors real-world autoscalers (AWS Auto Scaling, GCP Instance Groups)
extended to four resource dimensions.

### Algorithm

```
For each time step:
  1. Compute per-resource utilisation:
     cpu_pct  = min(cpu_raw / (capacity × 10), 100%)
     mem_pct  = min(mem_raw / (capacity × 10), 100%)
     net_pct  = min(net_raw / (capacity × 10), 100%)

  2. Check overload conditions:
     overload = (cpu_pct > 80%) OR (mem_pct > 80%) OR (net_pct > 85%)

  3. Scale-up: if overload persists for 2 consecutive steps
     capacity = min(capacity + 1, max_capacity)

  4. Scale-down: if ALL resources < 40% for 5 consecutive steps
     capacity = max(capacity - 1, min_capacity)
```

### Parameters

| Parameter              | Default | Description                              |
| ---------------------- | ------- | ---------------------------------------- |
| `cpu_threshold`        | 80.0%   | CPU overload threshold                    |
| `mem_threshold`        | 80.0%   | Memory overload threshold                 |
| `net_threshold`        | 85.0%   | Network I/O overload threshold            |
| `scale_down_threshold` | 40.0%   | All-resource low-utilisation threshold    |
| `consec_up`            | 2       | Consecutive overload steps to trigger up  |
| `consec_down`          | 5       | Consecutive low steps to trigger down     |
| `min_capacity`         | 1       | Minimum resource units                    |
| `max_capacity`         | 20      | Maximum resource units                    |

### Key Properties
- **Deliberate delay**: Requires 2 consecutive overload steps before scaling,
  preventing oscillation from transient spikes
- **Asymmetric thresholds**: Faster scale-up (2 steps) vs slower scale-down
  (5 steps) reflects real-world preference for availability over cost
- **Per-resource triggers**: Tracks which resource(s) triggered the action

---

## Predictive Scheduler

**File:** `model/predictive_scheduler.py`

ML-based proactive scheduler that forecasts demand 5 steps ahead using
the Combined (LSTM + ARIMA) ensemble model, with anomaly-aware threshold
adjustment.

### Algorithm

```
For each time step:
  1. Observe multi-resource utilisation and append to history

  2. Rate-of-change fast-path (spike detection):
     - Compute acceleration of CPU signal over last 4 steps
     - If acceleration > 15% of current capacity → immediate scale-up

  3. Anomaly-aware threshold adjustment:
     - If AnomalyDetector flags current observation:
       cpu_thresh  ← cpu_thresh  × 0.9  (lower by 10%)
       mem_thresh  ← mem_thresh  × 0.9
       net_thresh  ← net_thresh  × 0.9

  4. ML forecast (when model available):
     forecast = CombinedModel.predict(last_20_steps)  → shape (5, 4)
     - Scale-up if any forecasted resource exceeds threshold
     - Scale-down if all forecasted values < scale_down_threshold

  5. Fallback (no model): Use last observation as naive forecast

  6. Apply cooldown: minimum 3 steps between scaling actions
```

### Parameters

| Parameter              | Default | Description                              |
| ---------------------- | ------- | ---------------------------------------- |
| `window_size`          | 20      | Observation window for predictions        |
| `horizon`              | 5       | Forecast steps ahead                      |
| `cpu_up_thresh`        | 65.0%   | CPU proactive scale-up threshold          |
| `mem_up_thresh`        | 65.0%   | Memory proactive scale-up threshold       |
| `net_up_thresh`        | 70.0%   | Network proactive scale-up threshold      |
| `scale_down_threshold` | 30.0%   | All-resource low threshold for scale-in   |
| `cooldown_steps`       | 3       | Minimum steps between scaling actions     |
| `min_capacity`         | 1       | Minimum resource units                    |
| `max_capacity`         | 20      | Maximum resource units                    |

### Key Properties
- **Lower thresholds**: Scale-up triggers at 65% (vs 80% for reactive),
  providing a proactive safety margin
- **Anomaly integration**: Detected anomalies further lower thresholds
  by 10%, increasing sensitivity during unusual conditions
- **Spike fast-path**: Bypasses the ML forecast for sudden accelerations,
  providing immediate response to flash-sale or viral-event scenarios
- **Lazy model loading**: The Combined model and AnomalyDetector are
  loaded on first use, not at initialisation

---

## Metrics Collection

**File:** `model/metrics_collector.py`

Records per-step simulation data for both schedulers.

### Per-Step Record

| Field              | Type    | Description                              |
| ------------------ | ------- | ---------------------------------------- |
| `time_step`        | int     | Step index                                |
| `workload`         | float   | Raw workload intensity                    |
| `cpu_usage`        | float   | CPU utilisation %                         |
| `memory_usage`     | float   | Memory utilisation %                      |
| `network_io`       | float   | Network I/O utilisation %                 |
| `capacity`         | int     | Current resource units                    |
| `overload_cpu`     | bool    | CPU exceeded threshold                    |
| `overload_memory`  | bool    | Memory exceeded threshold                 |
| `overload_network` | bool    | Network exceeded threshold                |
| `overload_any`     | bool    | Any resource overloaded                   |
| `action`           | string  | `scale_up`, `scale_down`, or `hold`       |
| `trigger_resource` | string  | Which resource triggered the action       |
| `scheduler_type`   | string  | `reactive` or `predictive`                |
| `cost`             | float   | `capacity × cost_per_unit` for this step  |

### Summary Statistics

| Metric             | Description                                  |
| ------------------ | -------------------------------------------- |
| `overload_events`  | Total steps with any resource overloaded      |
| `overload_rate`    | Percentage of steps with overload             |
| `avg_cpu`          | Mean CPU utilisation across all steps         |
| `avg_memory`       | Mean memory utilisation across all steps      |
| `avg_network`      | Mean network I/O utilisation across all steps |
| `avg_capacity`     | Mean capacity across all steps                |
| `total_cost`       | Sum of per-step costs                         |
| `scale_up_count`   | Number of scale-up events                     |
| `scale_down_count` | Number of scale-down events                   |

### Overload Thresholds

| Resource    | Threshold | Description           |
| ----------- | --------- | --------------------- |
| CPU         | 80%       | Default overload level |
| Memory      | 80%       | Default overload level |
| Network I/O | 85%       | Higher due to burstiness |

---

## Evaluation Framework

**File:** `model/evaluate.py`

Runs both schedulers on identical workloads for fair comparison.

### Usage

```python
from model.evaluate import compare_schedulers

result = compare_schedulers(pattern="spike", steps=200, seed=42)
# result["reactive"]["summary"]["overload_events"]   → e.g. 15
# result["predictive"]["summary"]["overload_events"] → e.g. 3
```

### Comparison Workflow

1. Generate a multivariate workload: `(steps, 3)` array
2. Run `ReactiveScheduler` → collect `MetricsCollector` records
3. Run `PredictiveScheduler` → collect `MetricsCollector` records
4. Return both summaries and per-step records

### Expected Results

The predictive scheduler typically achieves:
- **Fewer overload events** (proactive scaling)
- **Lower average utilisation** (pre-provisioned capacity)
- **Higher total cost** (trade-off for reliability)
- **Fewer scaling actions** (smoother capacity curve)
