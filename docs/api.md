# REST API

Base URL: `http://localhost:8000/api`. All request and response bodies are JSON.

Every scheduler run and model comparison uses the **held-out test period** of
the training VM. `seed` is the **start offset** in 5-minute steps inside that
period; the name is kept for compatibility.

## ML models — `/api/ml/`

| Method | Path | Body / query | Returns |
|---|---|---|---|
| GET | `status/` | — | Readiness and test metrics for every model (baselines included), plus `meta` (split, `selected_model`, selection rule). `lstm.extra_info.training` holds the CNN-BiLSTM training curve (`history` of train/val loss per epoch, `best_epoch`, window counts). |
| POST | `train/` | `{"model_type": "nlinear"\|"gbr"\|"arima"\|"lstm"\|"combined"\|"all"}` | **202** `{"job_id", "job"}` — training runs in the background (see Jobs). `lstm` = the CNN-BiLSTM (3 seeds); `combined` = the adaptive ensemble (needs `lstm` and `gbr`). `all` runs the full pipeline (~20 min with a CUDA GPU, ~1.5 h on CPU). **409** with the running job if another job is busy. The finished job's `result.runs` holds the training records. |
| GET | `history/` | `?model_type=` | Training runs started from the API. |
| POST | `predict/` | `{"model_type": "gbr", "history": [...]}` | `{"prediction": {"cpu": [5], "memory": [5], "network": [5], "disk": [5]}}`. `history` is ≥ 10 CPU values or `[cpu, mem, net, disk]` rows. |
| POST | `predict-all/` | `{"history": [...]}` | Forecasts from every model. |
| POST | `compare-models/` | `{"steps": 50–1000, "seed": ≥0}` (400 if invalid) | Metrics for every model on that test slice (MAE, RMSE, skill, per-resource MAE, CPU R², hit rate) + CPU chart data, including `lstm_p90` (CNN-BiLSTM P90 band) when available. Saved to the DB. |
| GET | `compare-models/` | — | Saved comparisons (`metrics` holds everything). |
| POST | `statistical-validation/` | `{"n_vms": 0–50, "stride": 1–12}` | **202** `{"job_id"}` — runs in the background; the finished job's `result` holds per-VM MAE, summary with CIs and Holm-corrected Wilcoxon p-values vs persistence. **400** on out-of-range input, **409** if a job is running. |
| POST | `explain/` | `{"seed": 0}` (offset into the test period) | CNN-BiLSTM explanation for the forecast made at that point: `attention` (weights over the input window, oldest → newest, sum to 1), `attention_step_span` (steps per weight), `history` (the input window per resource), `p50`, `p90`, `offset`. **503** if the saved model cannot explain itself (e.g. an older artifact). |
| GET | `statistical-validation/` | — | Previous validation runs. |
| GET | `experiment-results/` | — | `outputs/experiments/summary.json` (forecast and scheduling tables, tests, `per_vm` skill by VM, `interval` P90 coverage) plus `ablation` (from `ablation.json`, if present) and the list of figures. `available: false` if not generated yet. |
| GET | `experiment-results/figures/<name>/` | — | PNG figure. Only the listed names are served. |

## Jobs and health

Long work (training, multi-VM validation) runs in a background worker, one
job at a time, so requests return immediately.

| Method | Path | Returns |
|---|---|---|
| GET | `/api/jobs/<id>/` | `{id, kind, params, status: queued\|running\|completed\|failed, progress, result, error, created_at, started_at, finished_at}`. Poll every few seconds until `completed` or `failed`. |
| GET | `/api/jobs/?kind=&status=` | Newest 50 jobs. Jobs left `running` by a server restart are marked `failed`. |
| GET | `/api/health/` | `{"status": "ok", "models_ready": {model: bool}, "experiments_available": bool}` — used by the sidebar status dot. |

The frontend helper `runJob(start)` in `src/services/api.js` starts a job (or
joins the running one on 409) and polls until it finishes.

## Scheduler — `/api/scheduler/`

Shared request body:

```json
{
  "steps": 200,             // 50–1000
  "seed": 0,                // start offset in the test period
  "target_util": 0.7,       // 0.3–0.95
  "model_type": null,       // any model incl. baselines; null = the proposed CNN-BiLSTM
  "use_margin": true,       // adaptive margin for the predictive scheduler
  "include_oracle": false   // compare/ only
}
```

| Method | Path | Returns |
|---|---|---|
| POST | `reactive/` | Run with per-step `actions`. |
| POST | `predictive/` | Same, with `forecast_model` and `use_margin`. |
| POST | `compare/` | `{"evaluation_id", "reactive", "predictive", "oracle"?, "demand"}`. Both runs use the same slice; `demand` holds the raw CPU, memory, network and disk of that slice for charts. |
| POST | `what-if/` | Schedulers on demand you supply (see below). Nothing is stored. |
| GET | `real-slice/?vm=890&offset=288&steps=144` | A held-out test-period slice of VM 193 (`primary`) or one of the 30 unseen evaluation VMs, with the 64 steps before it as history: `{vm_id, seen_in_training, offset, test_steps, warmup, demand, vms}`. Feed `demand` and `warmup` to `what-if/`. |
| GET | `runs/` | Run summaries (newest 200). |
| GET | `runs/<id>/` | One run with its actions. |

### What-if simulator — `POST /api/scheduler/what-if/`

```json
{
  "demand": {"cpu": [30, 31, ...], "memory": [...], "network": [...], "disk": [...]},  // 0–100, 12–400 values
  "warmup": 64,             // leading rows that are history only (padded to 64 with the first row)
  "target_util": 0.7,       // 0.5–0.9
  "delay_minutes": 15,      // capacity start-up delay: 5 or 15
  "model_type": null,       // null = the proposed CNN-BiLSTM
  "use_margin": true,
  "include_oracle": true
}
```

Shorter series repeat their last value; at most 288 steps (one day) are simulated.
Returns `demand` and `forecast` (the model's forecast made 5 minutes earlier) per
resource, `forecast_mae` and `persistence_mae` (5 minutes ahead), and per scheduler `capacity`, `unmet_rate`,
`unmet_steps`, `unmet_by_resource`, `avg_capacity` and `scale_ups`. The
predictive scheduler calls the model live at every step, on the same simulator
as the experiments.

Run summary fields:

* settings: `scheduler_type`, `target_util`, `forecast_model`, `use_margin`
* outcomes: `sla_violations`, `sla_violation_rate`, `overload_rate`,
  `avg_capacity`, `total_cost`
* scaling: `scale_up_count`, `scale_down_count`
* utilisation: `avg_cpu`, `avg_memory`, `avg_network`, `avg_disk`
* `overload_{cpu,memory,network,disk}_count`

Each action has:

* `time_step`, `workload` (CPU demand), `capacity`
* `cpu_usage`, `memory_usage`, `network_io`, `disk_io` (utilisation %)
* `overloaded`, `action`, `trigger_resource`

## Evaluation — `/api/evaluation/`

| Method | Path | Notes |
|---|---|---|
| POST | `run/` | Same body as scheduler `compare/` (without `include_oracle`). Stores a paired result with `r_*` / `p_*` fields, including `*_sla_violation_rate` and `*_avg_capacity`. |
| GET | `` | Saved evaluations (newest 50). |
| GET | `comparison/` | The latest one. |

## Dataset — `/api/simulation/`

| Method | Path | Notes |
|---|---|---|
| GET | `dataset-info/` | Trace length, split boundaries (steps and days), resource means, `training_vms` (training pool) and `evaluation_vms` (each: selection rule + list of `{vm_id, source, mean_cpu}`). |
| GET | `trace-preview/?steps=&seed=` | Raw rows for charts (downsampled to ≤ 500). |
| POST | `generate/` | Save a slice: `{"steps", "seed", "label"}`. |
| GET / DELETE | `runs/`, `runs/<id>/` | Saved slices. |

## Metrics and anomalies

| Method | Path | Notes |
|---|---|---|
| GET | `/api/metrics/?type=&pattern=` | Scheduler run summaries. |
| GET | `/api/metrics/summary/` | Averages overall and per scheduler type, including `avg_sla_violation`. |
| GET | `/api/anomaly/logs/` | Anomaly checks logged during predictive runs (newest 500). |
| GET | `/api/anomaly/summary/` | Counts and rate; z-score and Isolation Forest flags. |
