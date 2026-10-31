# ML Cloud Autoscaler & Scheduler — REST API Reference

Comprehensive reference documentation for the ML Cloud Autoscaler & Scheduler REST APIs. All endpoints accept and return JSON.

- **Base URL:** `http://localhost:8000/api`
- **Content-Type:** `application/json`
- **Authentication:** None required in local development mode.

## Current workload contract

The active API uses only the Bitbrains GWA-T-12 trace:

```text
pattern: bitbrains_trace
resources: cpu_usage, memory_usage, network_io, disk_io
values: normalized to [0, 100]
```

Some lower sections preserve historical examples from earlier project phases.
Use `bitbrains_trace` for current API requests and the four-resource response
shape.

---

## Table of Contents

- [Overview & Conventions](#overview--conventions)
  - [HTTP Status Codes](#http-status-codes)
  - [Error Response Format](#error-response-format)
  - [Common Enums & Data Types](#common-enums--data-types)
- [1. Simulation API (`/api/simulation/`)](#1-simulation-api)
  - [POST /api/simulation/generate/](#post-apisimulationgenerate)
  - [GET /api/simulation/runs/](#get-apisimulationruns)
  - [GET /api/simulation/runs/{id}/](#get-apisimulationrunsid)
  - [DELETE /api/simulation/runs/{id}/](#delete-apisimulationrunsid)
  - [GET /api/simulation/trace-preview/](#get-apisimulationtrace-preview)
- [2. Scheduler API (`/api/scheduler/`)](#2-scheduler-api)
  - [POST /api/scheduler/reactive/](#post-apischedulerreactive)
  - [POST /api/scheduler/predictive/](#post-apischedulerpredictive)
  - [POST /api/scheduler/compare/](#post-apischedulercompare)
  - [GET /api/scheduler/runs/](#get-apischedulerruns)
  - [GET /api/scheduler/runs/{id}/](#get-apischedulerrunsid)
- [3. ML Model API (`/api/ml/`)](#3-ml-model-api)
  - [POST /api/ml/train/](#post-apimltrain)
  - [GET /api/ml/status/](#get-apimlstatus)
  - [GET /api/ml/history/](#get-apimlhistory)
  - [POST /api/ml/predict/](#post-apimlpredict)
  - [POST /api/ml/predict-all/](#post-apimlpredict-all)
  - [POST /api/ml/compare-models/](#post-apimlcompare-models)
  - [GET /api/ml/compare-models/](#get-apimlcompare-models)
  - [POST /api/ml/statistical-validation/](#post-apimlstatistical-validation)
  - [GET /api/ml/statistical-validation/](#get-apimlstatistical-validation)
- [4. Metrics API (`/api/metrics/`)](#4-metrics-api)
  - [GET /api/metrics/](#get-apimetrics)
  - [GET /api/metrics/summary/](#get-apimetricssummary)
- [5. Evaluation API (`/api/evaluation/`)](#5-evaluation-api)
  - [POST /api/evaluation/run/](#post-apievaluationrun)
  - [GET /api/evaluation/](#get-apievaluation)
  - [GET /api/evaluation/comparison/](#get-apievaluationcomparison)
- [6. Anomaly API (`/api/anomaly/`)](#6-anomaly-api)
  - [GET /api/anomaly/logs/](#get-apianomalylogs)
  - [GET /api/anomaly/summary/](#get-apianomalysummary)

---

## Overview & Conventions

### HTTP Status Codes

| Code | Status | Meaning |
|---|---|---|
| `200` | OK | Request succeeded; returned resource data. |
| `201` | Created | Resource successfully generated/trained/evaluated and persisted. |
| `204` | No Content | Action succeeded with no response body (e.g. DELETE). |
| `400` | Bad Request | Validation failure, missing required fields, or unready model. |
| `404` | Not Found | Resource with specified identifier was not found. |
| `500` | Internal Server Error | Execution failure or unhandled exception during processing. |

### Error Response Format

Validation errors returned by Django REST Framework:
```json
{
  "field_name": [
    "Error description message."
  ]
}
```

Service and operational errors:
```json
{
  "error": "Model 'lstm' not ready. Please train it first."
}
```

### Common Enums & Data Types

- **Workload Patterns:**
  - `bitbrains_trace`: Bitbrains GWA-T-12 telemetry normalized to CPU, memory,
    network, and disk channels.
- **Model Types:**
  - `gbr`: Gradient Boosting Regressor (Scikit-Learn).
  - `lstm`: PyTorch multi-layer LSTM forecaster.
  - `arima`: Autoregressive Integrated Moving Average forecaster.
  - `combined`: Hybrid weighted ensemble combining LSTM and ARIMA predictions.
  - `all`: Meta-identifier for sequential training across all four models.
- **Scheduler Types:**
  - `reactive`: Threshold-based autoscaler reacting to immediate telemetry.
  - `predictive`: Proactive autoscaler driven by multi-step ahead ML forecasts.
- **Scheduler Actions:**
  - `scale_up`: Increment cluster VM capacity.
  - `scale_down`: Decrement cluster VM capacity.
  - `hold`: Keep capacity at the current provisioning level.

---

## 1. Simulation API

Endpoints for generating, inspecting, listing, and removing synthetic and real-world cluster workload traces.

### `POST /api/simulation/generate/`

Generates a multi-resource synthetic workload (CPU, Memory, Network) or samples real traces, persists the run as `WorkloadRun`, and saves all time-step datapoints as `WorkloadDataPoint` records.

#### Request
- **Headers:** `Content-Type: application/json`
- **Body:**
  | Field | Type | Required | Default | Description |
  |---|---|---|---|---|
  | `pattern` | `string` | No | `"bitbrains_trace"` | Current workload pattern: `bitbrains_trace` |
  | `steps` | `integer` | No | `200` | Number of time steps (`50` to `1000`) |
  | `seed` | `integer` | No | `42` | Random generator seed (`0` to `99999`) |
  | `label` | `string` | No | `""` | Optional human-readable description (max 120 chars) |

```json
{
  "pattern": "combined",
  "steps": 200,
  "seed": 42,
  "label": "Baseline Combined Workload"
}
```

#### Response: `201 Created`
```json
{
  "id": 1,
  "pattern": "combined",
  "steps": 200,
  "seed": 42,
  "label": "Baseline Combined Workload",
  "created_at": "2026-10-12T10:00:00.123456Z",
  "datapoints": [
    {
      "time_step": 0,
      "workload": 32.45,
      "memory_usage": 24.12,
      "network_io": 18.75
    },
    {
      "time_step": 1,
      "workload": 34.10,
      "memory_usage": 25.30,
      "network_io": 19.40
    }
  ]
}
```

#### Example Usage
```bash
curl -X POST http://localhost:8000/api/simulation/generate/ \
  -H "Content-Type: application/json" \
  -d '{
    "pattern": "spike",
    "steps": 250,
    "seed": 101,
    "label": "Spike evaluation test"
  }'
```

---

### `GET /api/simulation/runs/`

Retrieves a list of simulation run summaries (up to 100 most recent). Omits individual datapoints to reduce response payload size.

#### Request
- **Headers:** `Accept: application/json`
- **Query Parameters:** None

#### Response: `200 OK`
```json
[
  {
    "id": 1,
    "pattern": "combined",
    "steps": 200,
    "seed": 42,
    "label": "Baseline Combined Workload",
    "created_at": "2026-10-12T10:00:00.123456Z"
  },
  {
    "id": 2,
    "pattern": "spike",
    "steps": 250,
    "seed": 101,
    "label": "Spike evaluation test",
    "created_at": "2026-10-12T10:05:12.789012Z"
  }
]
```

#### Example Usage
```bash
curl -X GET http://localhost:8000/api/simulation/runs/
```

---

### `GET /api/simulation/runs/{id}/`

Retrieves the complete simulation run record identified by `{id}`, including all multi-resource datapoints.

#### Request
- **Headers:** `Accept: application/json`
- **Path Parameters:**
  - `id` (`integer`, required): ID of the simulation run.

#### Response: `200 OK`
```json
{
  "id": 1,
  "pattern": "combined",
  "steps": 200,
  "seed": 42,
  "label": "Baseline Combined Workload",
  "created_at": "2026-10-12T10:00:00.123456Z",
  "datapoints": [
    {
      "time_step": 0,
      "workload": 32.45,
      "memory_usage": 24.12,
      "network_io": 18.75
    },
    {
      "time_step": 1,
      "workload": 34.10,
      "memory_usage": 25.30,
      "network_io": 19.40
    }
  ]
}
```

#### Error: `404 Not Found`
```json
{
  "error": "Not found"
}
```

#### Example Usage
```bash
curl -X GET http://localhost:8000/api/simulation/runs/1/
```

---

### `DELETE /api/simulation/runs/{id}/`

Deletes a simulation run record and cascades deletion to all child datapoints.

#### Request
- **Path Parameters:**
  - `id` (`integer`, required): ID of the simulation run to delete.

#### Response: `204 No Content`
*(Empty response body)*

#### Error: `404 Not Found`
```json
{
  "error": "Not found"
}
```

#### Example Usage
```bash
curl -X DELETE http://localhost:8000/api/simulation/runs/1/
```

---

### `GET /api/simulation/trace-preview/`

Generates or samples workload records in memory without persisting them into the database. If more than 500 datapoints are generated, results are downsampled with an even stride to prevent frontend chart rendering bottlenecks.

#### Request
- **Headers:** `Accept: application/json`
- **Query Parameters:**
  | Parameter | Type | Required | Default | Description |
  |---|---|---|---|---|
  | `pattern` | `string` | No | `"bitbrains_trace"` | Bitbrains trace pattern |
  | `steps` | `integer` | No | `10000` | Number of steps to generate before subsampling |
  | `seed` | `integer` | No | `0` | Trace offset / seed value |

#### Response: `200 OK`
```json
[
  {
    "timestamp": 0,
    "cpu_usage": 44.21,
    "memory_usage": 51.80,
    "network_io": 33.15,
    "workload": 44.21
  },
  {
    "timestamp": 20,
    "cpu_usage": 48.65,
    "memory_usage": 53.12,
    "network_io": 36.40,
    "workload": 48.65
  }
]
```

#### Example Usage
```bash
curl -X GET "http://localhost:8000/api/simulation/trace-preview/?pattern=bitbrains_trace&steps=2000&seed=42"
```

---

## 2. Scheduler API

Endpoints for executing reactive and predictive autoscalers, benchmarking their behavior side-by-side, and reviewing scheduling action logs.

### `POST /api/scheduler/reactive/`

Executes the threshold-based reactive autoscaler across the simulated workload. Whenever CPU, Memory, or Network usage exceeds reactive threshold boundaries, the scheduler triggers scaling events. Actions and summary statistics are saved to the database.

#### Request
- **Headers:** `Content-Type: application/json`
- **Body:**
  | Field | Type | Required | Default | Description |
  |---|---|---|---|---|
  | `pattern` | `string` | No | `"bitbrains_trace"` | Workload pattern (`bitbrains_trace`) |
  | `steps` | `integer` | No | `200` | Number of time steps (`50` to `1000`) |
  | `seed` | `integer` | No | `42` | Random seed (`0` to `99999`) |

```json
{
  "pattern": "spike",
  "steps": 200,
  "seed": 42
}
```

#### Response: `201 Created`
```json
{
  "id": 10,
  "scheduler_type": "reactive",
  "pattern": "spike",
  "steps": 200,
  "seed": 42,
  "overload_events": 28,
  "overload_rate": 14.0,
  "avg_cpu": 58.45,
  "avg_memory": 46.20,
  "avg_network": 38.10,
  "avg_capacity": 6.4,
  "total_cost": 1280.0,
  "scale_up_count": 9,
  "scale_down_count": 4,
  "overload_cpu_count": 22,
  "overload_memory_count": 10,
  "overload_network_count": 5,
  "created_at": "2026-10-12T10:15:00.000000Z",
  "actions": [
    {
      "time_step": 0,
      "workload": 30.5,
      "capacity": 5,
      "cpu_usage": 42.0,
      "memory_usage": 35.1,
      "network_io": 22.0,
      "overloaded": false,
      "action": "hold",
      "trigger_resource": "none"
    },
    {
      "time_step": 1,
      "workload": 85.0,
      "capacity": 5,
      "cpu_usage": 92.5,
      "memory_usage": 88.0,
      "network_io": 70.4,
      "overloaded": true,
      "action": "scale_up",
      "trigger_resource": "cpu"
    }
  ]
}
```

#### Example Usage
```bash
curl -X POST http://localhost:8000/api/scheduler/reactive/ \
  -H "Content-Type: application/json" \
  -d '{
    "pattern": "spike",
    "steps": 200,
    "seed": 42
  }'
```

---

### `POST /api/scheduler/predictive/`

Executes the ML-driven predictive autoscaler. Utilizes multi-step ahead workload forecasts to proactively scale cloud resources before demand spikes arrive, minimizing SLA overloads and avoiding unnecessary over-provisioning.

#### Request
- **Headers:** `Content-Type: application/json`
- **Body:**
  | Field | Type | Required | Default | Description |
  |---|---|---|---|---|
  | `pattern` | `string` | No | `"bitbrains_trace"` | Workload pattern (`bitbrains_trace`) |
  | `steps` | `integer` | No | `200` | Number of time steps (`50` to `1000`) |
  | `seed` | `integer` | No | `42` | Random seed (`0` to `99999`) |

```json
{
  "pattern": "spike",
  "steps": 200,
  "seed": 42
}
```

#### Response: `201 Created`
```json
{
  "id": 11,
  "scheduler_type": "predictive",
  "pattern": "spike",
  "steps": 200,
  "seed": 42,
  "overload_events": 9,
  "overload_rate": 4.5,
  "avg_cpu": 52.10,
  "avg_memory": 41.50,
  "avg_network": 34.20,
  "avg_capacity": 6.8,
  "total_cost": 1360.0,
  "scale_up_count": 6,
  "scale_down_count": 3,
  "overload_cpu_count": 7,
  "overload_memory_count": 3,
  "overload_network_count": 1,
  "created_at": "2026-10-12T10:15:05.000000Z",
  "actions": [
    {
      "time_step": 0,
      "workload": 30.5,
      "capacity": 5,
      "cpu_usage": 42.0,
      "memory_usage": 35.1,
      "network_io": 22.0,
      "overloaded": false,
      "action": "hold",
      "trigger_resource": "none"
    },
    {
      "time_step": 1,
      "workload": 85.0,
      "capacity": 7,
      "cpu_usage": 68.2,
      "memory_usage": 62.1,
      "network_io": 48.0,
      "overloaded": false,
      "action": "hold",
      "trigger_resource": "none"
    }
  ]
}
```

#### Example Usage
```bash
curl -X POST http://localhost:8000/api/scheduler/predictive/ \
  -H "Content-Type: application/json" \
  -d '{
    "pattern": "spike",
    "steps": 200,
    "seed": 42
  }'
```

---

### `POST /api/scheduler/compare/`

Executes **both** reactive and predictive schedulers across the exact same workload parameters and persists the evaluation. Returns full side-by-side run details containing summary KPIs and step-by-step action records for both models.

#### Request
- **Headers:** `Content-Type: application/json`
- **Body:**
  | Field | Type | Required | Default | Description |
  |---|---|---|---|---|
  | `pattern` | `string` | No | `"combined"` | Workload pattern |
  | `steps` | `integer` | No | `200` | Number of steps (`50` to `1000`) |
  | `seed` | `integer` | No | `42` | Random seed (`0` to `99999`) |

```json
{
  "pattern": "spike",
  "steps": 200,
  "seed": 42
}
```

#### Response: `201 Created`
```json
{
  "reactive": {
    "id": 12,
    "scheduler_type": "reactive",
    "pattern": "spike",
    "steps": 200,
    "seed": 42,
    "overload_events": 28,
    "overload_rate": 14.0,
    "avg_cpu": 58.45,
    "avg_memory": 46.20,
    "avg_network": 38.10,
    "avg_capacity": 6.4,
    "total_cost": 1280.0,
    "scale_up_count": 9,
    "scale_down_count": 4,
    "overload_cpu_count": 22,
    "overload_memory_count": 10,
    "overload_network_count": 5,
    "created_at": "2026-10-12T10:16:00.000000Z",
    "actions": [
      {
        "time_step": 0,
        "workload": 30.5,
        "capacity": 5,
        "cpu_usage": 42.0,
        "memory_usage": 35.1,
        "network_io": 22.0,
        "overloaded": false,
        "action": "hold",
        "trigger_resource": "none"
      }
    ]
  },
  "predictive": {
    "id": 13,
    "scheduler_type": "predictive",
    "pattern": "spike",
    "steps": 200,
    "seed": 42,
    "overload_events": 9,
    "overload_rate": 4.5,
    "avg_cpu": 52.10,
    "avg_memory": 41.50,
    "avg_network": 34.20,
    "avg_capacity": 6.8,
    "total_cost": 1360.0,
    "scale_up_count": 6,
    "scale_down_count": 3,
    "overload_cpu_count": 7,
    "overload_memory_count": 3,
    "overload_network_count": 1,
    "created_at": "2026-10-12T10:16:02.000000Z",
    "actions": [
      {
        "time_step": 0,
        "workload": 30.5,
        "capacity": 5,
        "cpu_usage": 42.0,
        "memory_usage": 35.1,
        "network_io": 22.0,
        "overloaded": false,
        "action": "hold",
        "trigger_resource": "none"
      }
    ]
  }
}
```

#### Example Usage
```bash
curl -X POST http://localhost:8000/api/scheduler/compare/ \
  -H "Content-Type: application/json" \
  -d '{
    "pattern": "combined",
    "steps": 300,
    "seed": 42
  }'
```

---

### `GET /api/scheduler/runs/`

Retrieves a summary list of all scheduler runs (up to 200 items). Actions arrays are excluded.

#### Request
- **Headers:** `Accept: application/json`

#### Response: `200 OK`
```json
[
  {
    "id": 13,
    "scheduler_type": "predictive",
    "pattern": "spike",
    "steps": 200,
    "seed": 42,
    "overload_events": 9,
    "overload_rate": 4.5,
    "avg_cpu": 52.1,
    "avg_memory": 41.5,
    "avg_network": 34.2,
    "avg_capacity": 6.8,
    "total_cost": 1360.0,
    "scale_up_count": 6,
    "scale_down_count": 3,
    "overload_cpu_count": 7,
    "overload_memory_count": 3,
    "overload_network_count": 1,
    "created_at": "2026-10-12T10:16:02.000000Z"
  }
]
```

#### Example Usage
```bash
curl -X GET http://localhost:8000/api/scheduler/runs/
```

---

### `GET /api/scheduler/runs/{id}/`

Retrieves complete details of a specific scheduler run, including its entire array of time-step scaling actions.

#### Request
- **Path Parameters:**
  - `id` (`integer`, required): ID of the scheduler run.

#### Response: `200 OK`
```json
{
  "id": 13,
  "scheduler_type": "predictive",
  "pattern": "spike",
  "steps": 200,
  "seed": 42,
  "overload_events": 9,
  "overload_rate": 4.5,
  "avg_cpu": 52.1,
  "avg_memory": 41.5,
  "avg_network": 34.2,
  "avg_capacity": 6.8,
  "total_cost": 1360.0,
  "scale_up_count": 6,
  "scale_down_count": 3,
  "overload_cpu_count": 7,
  "overload_memory_count": 3,
  "overload_network_count": 1,
  "created_at": "2026-10-12T10:16:02.000000Z",
  "actions": [
    {
      "time_step": 0,
      "workload": 30.5,
      "capacity": 5,
      "cpu_usage": 42.0,
      "memory_usage": 35.1,
      "network_io": 22.0,
      "overloaded": false,
      "action": "hold",
      "trigger_resource": "none"
    }
  ]
}
```

#### Example Usage
```bash
curl -X GET http://localhost:8000/api/scheduler/runs/13/
```

---

## 3. ML Model API

Endpoints for training machine learning models, querying readiness, obtaining multi-resource predictions, and conducting statistical validation experiments.

### `POST /api/ml/train/`

Triggers synchronous model training for a specific model or trains all models sequentially (`gbr` → `lstm` → `arima` → `combined`).

#### Request
- **Headers:** `Content-Type: application/json`
- **Body:**
  | Field | Type | Required | Default | Description |
  |---|---|---|---|---|
  | `model_type` | `string` | No | `"gbr"` | One of: `gbr`, `lstm`, `arima`, `combined`, `all` |

```json
{
  "model_type": "lstm"
}
```

#### Response: `201 Created`

*Single model training (`model_type: "lstm"`):*
```json
{
  "id": 5,
  "model_type": "lstm",
  "status": "completed",
  "rmse": 4.1250,
  "mae": 3.2105,
  "r2": 0.9412,
  "accuracy": 0.7250,
  "extra_info": {
    "cpu_r2": 0.9520,
    "memory_r2": 0.9380,
    "network_r2": 0.9336
  },
  "error_msg": "",
  "started_at": "2026-10-12T10:20:00.000000Z",
  "finished_at": "2026-10-12T10:20:35.000000Z"
}
```

*When `model_type: "all"` is supplied, an array of all four run records is returned:*
```json
[
  { "id": 6, "model_type": "gbr", "status": "completed", "r2": 0.9124, ... },
  { "id": 7, "model_type": "lstm", "status": "completed", "r2": 0.9412, ... },
  { "id": 8, "model_type": "arima", "status": "completed", "r2": 0.6510, ... },
  { "id": 9, "model_type": "combined", "status": "completed", "r2": 0.8140, ... }
]
```

#### Example Usage
```bash
# Train single model
curl -X POST http://localhost:8000/api/ml/train/ \
  -H "Content-Type: application/json" \
  -d '{"model_type": "lstm"}'

# Train all models
curl -X POST http://localhost:8000/api/ml/train/ \
  -H "Content-Type: application/json" \
  -d '{"model_type": "all"}'
```

---

### `GET /api/ml/status/`

Returns the operational readiness and latest evaluation metrics (R², RMSE, MAE, accuracy) for all four models. If database records are absent, fallback values are loaded from `training_summary.json`.

#### Request
- **Headers:** `Accept: application/json`

#### Response: `200 OK`
```json
{
  "statuses": {
    "gbr": true,
    "lstm": true,
    "arima": true,
    "combined": true
  },
  "gbr": {
    "ready": true,
    "r2": 0.9124,
    "rmse": 4.8521,
    "mae": 3.3398,
    "accuracy": 0.7165,
    "extra_info": {},
    "finished_at": "2026-10-12T10:21:00.000000Z"
  },
  "lstm": {
    "ready": true,
    "r2": 0.9412,
    "rmse": 4.1250,
    "mae": 3.2105,
    "accuracy": 0.7250,
    "extra_info": { "cpu_r2": 0.952 },
    "finished_at": "2026-10-12T10:20:35.000000Z"
  },
  "arima": {
    "ready": true,
    "r2": 0.6510,
    "rmse": 6.8506,
    "mae": 5.1267,
    "accuracy": 0.6604,
    "extra_info": {},
    "finished_at": "2026-10-12T10:21:20.000000Z"
  },
  "combined": {
    "ready": true,
    "r2": 0.8140,
    "rmse": 5.5280,
    "mae": 4.1618,
    "accuracy": 0.6854,
    "extra_info": { "w_lstm": 0.58, "w_arima": 0.42 },
    "finished_at": "2026-10-12T10:21:40.000000Z"
  }
}
```

#### Example Usage
```bash
curl -X GET http://localhost:8000/api/ml/status/
```

---

### `GET /api/ml/history/`

Retrieves historical model training run records sorted from newest to oldest.

#### Request
- **Headers:** `Accept: application/json`
- **Query Parameters:**
  | Parameter | Type | Required | Description |
  |---|---|---|---|
  | `model_type` | `string` | No | Filter by model: `gbr`, `lstm`, `arima`, or `combined` |

#### Response: `200 OK`
```json
[
  {
    "id": 7,
    "model_type": "lstm",
    "status": "completed",
    "rmse": 4.1250,
    "mae": 3.2105,
    "r2": 0.9412,
    "accuracy": 0.7250,
    "extra_info": { "cpu_r2": 0.952 },
    "error_msg": "",
    "started_at": "2026-10-12T10:20:00.000000Z",
    "finished_at": "2026-10-12T10:20:35.000000Z"
  }
]
```

#### Example Usage
```bash
curl -X GET "http://localhost:8000/api/ml/history/?model_type=lstm"
```

---

### `POST /api/ml/predict/`

Runs multi-resource inference using a single specified model on a supplied window of history data points. Generates 5-step ahead forecasts for CPU, Memory, and Network.

#### Request
- **Headers:** `Content-Type: application/json`
- **Body:**
  | Field | Type | Required | Default | Description |
  |---|---|---|---|---|
  | `model_type` | `string` | No | `"gbr"` | Model: `gbr`, `lstm`, `arima`, `combined` |
  | `history` | `number[]` | Yes | — | Array of float readings (min length: `10`, ideally 20 readings) |

```json
{
  "model_type": "lstm",
  "history": [25.1, 26.4, 28.0, 31.2, 33.5, 36.0, 39.4, 42.1, 44.5, 48.0, 52.3, 55.0, 58.1, 60.2, 62.5, 65.1, 67.4, 70.0, 72.3, 75.0]
}
```

#### Response: `200 OK`
```json
{
  "prediction": {
    "cpu": [77.45, 79.80, 81.25, 83.10, 85.00],
    "memory": [65.20, 66.85, 68.10, 69.50, 71.05],
    "network_io": [52.10, 53.40, 55.00, 56.20, 57.80]
  },
  "model_type": "lstm"
}
```

#### Error: `400 Bad Request`
```json
{
  "error": "Model 'lstm' not ready. Please train it first."
}
```

#### Example Usage
```bash
curl -X POST http://localhost:8000/api/ml/predict/ \
  -H "Content-Type: application/json" \
  -d '{
    "model_type": "lstm",
    "history": [25, 26, 28, 30, 32, 35, 38, 40, 42, 45, 48, 50, 52, 55, 58, 60, 62, 65, 68, 70]
  }'
```

---

### `POST /api/ml/predict-all/`

Executes multi-resource inference across all available models simultaneously on the supplied history window.

#### Request
- **Headers:** `Content-Type: application/json`
- **Body:**
  | Field | Type | Required | Description |
  |---|---|---|---|
  | `history` | `number[]` | Yes | Array of numerical history values (min length: `10`) |

```json
{
  "history": [25, 26, 28, 30, 32, 35, 38, 40, 42, 45, 48, 50, 52, 55, 58, 60, 62, 65, 68, 70]
}
```

#### Response: `200 OK`
```json
{
  "statuses": {
    "gbr": true,
    "lstm": true,
    "arima": true,
    "combined": true
  },
  "predictions": {
    "gbr": {
      "cpu": [72.10, 73.40, 75.10, 76.80, 78.50],
      "memory": [60.50, 61.80, 63.20, 64.50, 66.00],
      "network": [48.20, 49.50, 50.80, 52.00, 53.40]
    },
    "lstm": {
      "cpu": [73.50, 75.80, 78.20, 80.50, 83.10],
      "memory": [61.40, 63.10, 65.00, 67.20, 69.50],
      "network": [49.10, 50.80, 52.40, 54.10, 56.00]
    },
    "arima": {
      "cpu": [71.80, 73.20, 74.50, 75.90, 77.20],
      "memory": [59.80, 61.00, 62.10, 63.20, 64.50],
      "network": [47.50, 48.60, 49.70, 50.80, 51.90]
    },
    "combined": {
      "cpu": [72.75, 74.65, 76.55, 78.45, 80.45],
      "memory": [60.70, 62.15, 63.70, 65.40, 67.25],
      "network": [48.40, 49.80, 51.20, 52.60, 54.15]
    }
  }
}
```

#### Example Usage
```bash
curl -X POST http://localhost:8000/api/ml/predict-all/ \
  -H "Content-Type: application/json" \
  -d '{
    "history": [25, 26, 28, 30, 32, 35, 38, 40, 42, 45, 48, 50, 52, 55, 58, 60, 62, 65, 68, 70]
  }'
```

---

### `POST /api/ml/compare-models/`

Executes live inference comparison across all four models on a freshly generated or sampled workload series. Computes real-time R², RMSE, MAE, and accuracy metrics (overall and per-resource), generates chart curve points, determines the best model, and persists the result to `ModelComparisonResult`.

#### Request
- **Headers:** `Content-Type: application/json`
- **Body:**
  | Field | Type | Required | Default | Description |
  |---|---|---|---|---|
  | `pattern` | `string` | No | `"combined"` | Workload pattern |
  | `steps` | `integer` | No | `300` | Number of steps |
  | `seed` | `integer` | No | `42` | Random seed |

```json
{
  "pattern": "spike",
  "steps": 300,
  "seed": 42
}
```

#### Response: `201 Created`
```json
{
  "id": 4,
  "best_model": "lstm",
  "metrics": {
    "gbr": {
      "r2": 0.6535,
      "rmse": 6.4982,
      "mae": 4.5445,
      "accuracy": 0.7165,
      "cpu_r2": 0.6720,
      "cpu_rmse": 6.2100,
      "mem_r2": 0.6410,
      "mem_rmse": 6.5500,
      "net_r2": 0.6475,
      "net_rmse": 6.7346,
      "ready": true
    },
    "lstm": {
      "r2": 0.7890,
      "rmse": 4.8520,
      "mae": 3.6520,
      "accuracy": 0.8120,
      "cpu_r2": 0.8120,
      "cpu_rmse": 4.5200,
      "mem_r2": 0.7780,
      "mem_rmse": 5.0100,
      "net_r2": 0.7770,
      "net_rmse": 5.0260,
      "ready": true
    },
    "arima": {
      "r2": 0.5679,
      "rmse": 7.2567,
      "mae": 5.2354,
      "accuracy": 0.6604,
      "cpu_r2": 0.5810,
      "cpu_rmse": 7.1200,
      "mem_r2": 0.5590,
      "mem_rmse": 7.3400,
      "net_r2": 0.5637,
      "net_rmse": 7.3101,
      "ready": true
    },
    "combined": {
      "r2": 0.7266,
      "rmse": 5.7457,
      "mae": 4.1802,
      "accuracy": 0.7540,
      "cpu_r2": 0.7450,
      "cpu_rmse": 5.5100,
      "mem_r2": 0.7150,
      "mem_rmse": 5.8900,
      "net_r2": 0.7198,
      "net_rmse": 5.8371,
      "ready": true
    }
  },
  "chart": {
    "timestamps": [80, 85, 90, 95, 100],
    "actual": [45.2, 52.1, 68.4, 82.0, 74.3],
    "gbr": [44.8, 50.2, 62.1, 75.4, 71.2],
    "lstm": [45.1, 51.8, 67.2, 80.9, 73.8],
    "arima": [43.9, 49.1, 59.8, 71.0, 68.5],
    "combined": [44.6, 50.7, 64.1, 76.7, 71.6]
  }
}
```

#### Example Usage
```bash
curl -X POST http://localhost:8000/api/ml/compare-models/ \
  -H "Content-Type: application/json" \
  -d '{
    "pattern": "spike",
    "steps": 300,
    "seed": 42
  }'
```

---

### `GET /api/ml/compare-models/`

Retrieves saved model comparison evaluation records from the database.

#### Request
- **Headers:** `Accept: application/json`

#### Response: `200 OK`
```json
[
  {
    "id": 4,
    "created_at": "2026-10-12T10:25:00.000000Z",
    "series_length": 300,
    "pattern": "spike",
    "seed": 42,
    "best_model": "lstm",
    "gbr_rmse": 6.4982,
    "gbr_mae": 4.5445,
    "gbr_r2": 0.6535,
    "gbr_accuracy": 0.7165,
    "lstm_rmse": 4.8520,
    "lstm_mae": 3.6520,
    "lstm_r2": 0.7890,
    "lstm_accuracy": 0.8120,
    "arima_rmse": 7.2567,
    "arima_mae": 5.2354,
    "arima_r2": 0.5679,
    "arima_accuracy": 0.6604,
    "combined_rmse": 5.7457,
    "combined_mae": 4.1802,
    "combined_r2": 0.7266,
    "combined_accuracy": 0.7540
  }
]
```

#### Example Usage
```bash
curl -X GET http://localhost:8000/api/ml/compare-models/
```

---

### `POST /api/ml/statistical-validation/`

Runs a multi-run Monte Carlo statistical validation experiment across `n_runs` independent trials with diverse random seeds. Evaluates per-run R², computes aggregate statistics (mean, std, median, min, max), calculates model win rates, and executes pairwise differential tests between LSTM and baseline models. Persists results as `StatisticalValidationRun`.

#### Request
- **Headers:** `Content-Type: application/json`
- **Body:**
  | Field | Type | Required | Default | Description |
  |---|---|---|---|---|
  | `n_runs` | `integer` | No | `20` | Number of independent experimental runs |
  | `pattern` | `string` | No | `"combined"` | Workload pattern to test |
  | `steps` | `integer` | No | `300` | Number of steps per run |

```json
{
  "n_runs": 20,
  "pattern": "combined",
  "steps": 300
}
```

#### Response: `201 Created`
```json
{
  "id": 1,
  "n_runs": 20,
  "pattern": "combined",
  "steps": 300,
  "elapsed_seconds": 18.4,
  "runs": [
    {
      "run": 1,
      "seed": 100,
      "lstm_r2": 0.9450,
      "lstm_rmse": 4.0210,
      "lstm_mae": 3.1200,
      "gbr_r2": 0.9120,
      "gbr_rmse": 4.7500,
      "gbr_mae": 3.6500,
      "arima_r2": 0.6840,
      "arima_rmse": 6.8900,
      "arima_mae": 5.2100,
      "combined_r2": 0.8350,
      "combined_rmse": 5.4200,
      "combined_mae": 4.1500,
      "winner": "lstm"
    }
  ],
  "summary": {
    "lstm": {
      "mean_r2": 0.9385,
      "std_r2": 0.0142,
      "min_r2": 0.9110,
      "max_r2": 0.9580,
      "median_r2": 0.9395,
      "n_valid": 20
    },
    "gbr": {
      "mean_r2": 0.9080,
      "std_r2": 0.0210,
      "min_r2": 0.8710,
      "max_r2": 0.9310,
      "median_r2": 0.9090,
      "n_valid": 20
    },
    "arima": {
      "mean_r2": 0.6720,
      "std_r2": 0.0380,
      "min_r2": 0.6050,
      "max_r2": 0.7210,
      "median_r2": 0.6740,
      "n_valid": 20
    },
    "combined": {
      "mean_r2": 0.8290,
      "std_r2": 0.0250,
      "min_r2": 0.7850,
      "max_r2": 0.8650,
      "median_r2": 0.8310,
      "n_valid": 20
    }
  },
  "win_counts": {
    "lstm": 18,
    "gbr": 2,
    "arima": 0,
    "combined": 0
  },
  "win_rates": {
    "lstm": 0.9000,
    "gbr": 0.1000,
    "arima": 0.0000,
    "combined": 0.0000
  },
  "lstm_win_rate": 0.9000,
  "pairwise": {
    "lstm_vs_gbr": {
      "lstm_wins": 18,
      "total_runs": 20,
      "lstm_win_pct": 90.0,
      "mean_diff": 0.0305,
      "std_diff": 0.0162
    },
    "lstm_vs_arima": {
      "lstm_wins": 20,
      "total_runs": 20,
      "lstm_win_pct": 100.0,
      "mean_diff": 0.2665,
      "std_diff": 0.0341
    },
    "lstm_vs_combined": {
      "lstm_wins": 20,
      "total_runs": 20,
      "lstm_win_pct": 100.0,
      "mean_diff": 0.1095,
      "std_diff": 0.0215
    }
  }
}
```

#### Example Usage
```bash
curl -X POST http://localhost:8000/api/ml/statistical-validation/ \
  -H "Content-Type: application/json" \
  -d '{
    "n_runs": 20,
    "pattern": "combined",
    "steps": 300
  }'
```

---

### `GET /api/ml/statistical-validation/`

Retrieves the 10 most recent statistical validation runs with aggregate results and full trial payloads.

#### Request
- **Headers:** `Accept: application/json`

#### Response: `200 OK`
```json
[
  {
    "id": 1,
    "n_runs": 20,
    "pattern": "combined",
    "steps": 300,
    "elapsed_seconds": 18.4,
    "lstm_win_rate": 0.90,
    "lstm_mean_r2": 0.9385,
    "lstm_std_r2": 0.0142,
    "gbr_mean_r2": 0.9080,
    "arima_mean_r2": 0.6720,
    "combined_mean_r2": 0.8290,
    "created_at": "2026-10-12T10:28:00.000000Z",
    "full_results": { ... }
  }
]
```

#### Example Usage
```bash
curl -X GET http://localhost:8000/api/ml/statistical-validation/
```

---

## 4. Metrics API

Endpoints for querying scheduler execution telemetry, historical logs, and aggregated operational KPIs.

### `GET /api/metrics/`

Lists scheduler execution metric summaries (up to 200 items), with optional query parameters to filter by autoscaler type or workload pattern.

#### Request
- **Headers:** `Accept: application/json`
- **Query Parameters:**
  | Parameter | Type | Required | Description |
  |---|---|---|---|
  | `type` | `string` | No | Filter by scheduler type (`reactive` or `predictive`) |
  | `pattern` | `string` | No | Filter by workload pattern (`bitbrains_trace`) |

#### Response: `200 OK`
```json
[
  {
    "id": 13,
    "scheduler_type": "predictive",
    "pattern": "spike",
    "steps": 200,
    "seed": 42,
    "overload_events": 9,
    "overload_rate": 4.5,
    "avg_cpu": 52.1,
    "avg_memory": 41.5,
    "avg_network": 34.2,
    "avg_capacity": 6.8,
    "total_cost": 1360.0,
    "scale_up_count": 6,
    "scale_down_count": 3,
    "overload_cpu_count": 7,
    "overload_memory_count": 3,
    "overload_network_count": 1,
    "created_at": "2026-10-12T10:16:02.000000Z"
  }
]
```

#### Example Usage
```bash
# Filter by scheduler type
curl -X GET "http://localhost:8000/api/metrics/?type=predictive"

# Filter by type and pattern
curl -X GET "http://localhost:8000/api/metrics/?type=predictive&pattern=spike"
```

---

### `GET /api/metrics/summary/`

Calculates aggregate Key Performance Indicators (KPIs) across all recorded scheduler runs, broken down into overall, reactive, and predictive clusters.

#### Request
- **Headers:** `Accept: application/json`

#### Response: `200 OK`
```json
{
  "overall": {
    "total_runs": 30,
    "avg_overload": 9.25,
    "avg_cpu": 55.30,
    "avg_memory": 43.85,
    "avg_network": 36.15,
    "avg_capacity": 6.60,
    "total_cost": 39600.0,
    "scale_up_count": 225,
    "scale_down_count": 105,
    "overload_cpu_count": 435,
    "overload_memory_count": 195,
    "overload_network_count": 90
  },
  "reactive": {
    "total_runs": 15,
    "avg_overload": 14.00,
    "avg_cpu": 58.45,
    "avg_memory": 46.20,
    "avg_network": 38.10,
    "avg_capacity": 6.40,
    "scale_up_count": 135,
    "scale_down_count": 60
  },
  "predictive": {
    "total_runs": 15,
    "avg_overload": 4.50,
    "avg_cpu": 52.10,
    "avg_memory": 41.50,
    "avg_network": 34.20,
    "avg_capacity": 6.80,
    "scale_up_count": 90,
    "scale_down_count": 45
  }
}
```

#### Example Usage
```bash
curl -X GET http://localhost:8000/api/metrics/summary/
```

---

## 5. Evaluation API

Endpoints for executing formal comparison evaluations between reactive and predictive schedulers, archiving experimental comparisons, and generating report summaries.

### `POST /api/evaluation/run/`

Runs both reactive and predictive schedulers on the target workload, calculates comparative SLA overload reduction percentages and cost deltas, and saves the result as an `EvaluationResult` record linked to both underlying scheduler runs.

#### Request
- **Headers:** `Content-Type: application/json`
- **Body:**
  | Field | Type | Required | Default | Description |
  |---|---|---|---|---|
  | `pattern` | `string` | No | `"combined"` | Workload pattern |
  | `steps` | `integer` | No | `200` | Number of steps (`50` to `1000`) |
  | `seed` | `integer` | No | `42` | Random seed (`0` to `99999`) |

```json
{
  "pattern": "spike",
  "steps": 200,
  "seed": 42
}
```

#### Response: `201 Created`
```json
{
  "id": 1,
  "pattern": "spike",
  "steps": 200,
  "seed": 42,
  "r_overload_events": 28,
  "r_overload_rate": 14.0,
  "r_avg_cpu": 58.45,
  "r_total_cost": 1280.0,
  "r_scale_up": 9,
  "r_scale_down": 4,
  "p_overload_events": 9,
  "p_overload_rate": 4.5,
  "p_avg_cpu": 52.1,
  "p_total_cost": 1360.0,
  "p_scale_up": 6,
  "p_scale_down": 3,
  "overload_reduction": 67.86,
  "cost_difference": 80.0,
  "reactive_run_id": 12,
  "predictive_run_id": 13,
  "created_at": "2026-10-12T10:30:00.000000Z"
}
```

#### Example Usage
```bash
curl -X POST http://localhost:8000/api/evaluation/run/ \
  -H "Content-Type: application/json" \
  -d '{
    "pattern": "spike",
    "steps": 200,
    "seed": 42
  }'
```

---

### `GET /api/evaluation/`

Lists up to 50 saved evaluation runs, including nested summaries of both the reactive and predictive underlying scheduler runs.

#### Request
- **Headers:** `Accept: application/json`

#### Response: `200 OK`
```json
[
  {
    "id": 1,
    "pattern": "spike",
    "steps": 200,
    "seed": 42,
    "overload_reduction": 67.86,
    "cost_difference": 80.0,
    "created_at": "2026-10-12T10:30:00.000000Z",
    "reactive": {
      "id": 12,
      "scheduler_type": "reactive",
      "pattern": "spike",
      "steps": 200,
      "seed": 42,
      "overload_events": 28,
      "overload_rate": 14.0,
      "avg_cpu": 58.45,
      "avg_memory": 46.2,
      "avg_network": 38.1,
      "avg_capacity": 6.4,
      "total_cost": 1280.0,
      "scale_up_count": 9,
      "scale_down_count": 4,
      "overload_cpu_count": 22,
      "overload_memory_count": 10,
      "overload_network_count": 5,
      "created_at": "2026-10-12T10:16:00.000000Z"
    },
    "predictive": {
      "id": 13,
      "scheduler_type": "predictive",
      "pattern": "spike",
      "steps": 200,
      "seed": 42,
      "overload_events": 9,
      "overload_rate": 4.5,
      "avg_cpu": 52.1,
      "avg_memory": 41.5,
      "avg_network": 34.2,
      "avg_capacity": 6.8,
      "total_cost": 1360.0,
      "scale_up_count": 6,
      "scale_down_count": 3,
      "overload_cpu_count": 7,
      "overload_memory_count": 3,
      "overload_network_count": 1,
      "created_at": "2026-10-12T10:16:02.000000Z"
    },
    "r_overload_events": 28,
    "r_overload_rate": 14.0,
    "r_avg_cpu": 58.45,
    "r_total_cost": 1280.0,
    "r_scale_up": 9,
    "r_scale_down": 4,
    "p_overload_events": 9,
    "p_overload_rate": 4.5,
    "p_avg_cpu": 52.1,
    "p_total_cost": 1360.0,
    "p_scale_up": 6,
    "p_scale_down": 3
  }
]
```

#### Example Usage
```bash
curl -X GET http://localhost:8000/api/evaluation/
```

---

### `GET /api/evaluation/comparison/`

Retrieves the latest saved evaluation comparison result. Optionally filters by workload pattern. Commonly invoked by Findings and automated report generation dashboards.

#### Request
- **Headers:** `Accept: application/json`
- **Query Parameters:**
  | Parameter | Type | Required | Description |
  |---|---|---|---|
  | `pattern` | `string` | No | Workload pattern filter (e.g. `combined`, `spike`) |

#### Response: `200 OK`
```json
{
  "id": 1,
  "pattern": "spike",
  "steps": 200,
  "seed": 42,
  "overload_reduction": 67.86,
  "cost_difference": 80.0,
  "created_at": "2026-10-12T10:30:00.000000Z",
  "reactive": {
    "id": 12,
    "scheduler_type": "reactive",
    "pattern": "spike",
    "steps": 200,
    "seed": 42,
    "overload_events": 28,
    "overload_rate": 14.0,
    "avg_cpu": 58.45,
    "avg_memory": 46.2,
    "avg_network": 38.1,
    "avg_capacity": 6.4,
    "total_cost": 1280.0,
    "scale_up_count": 9,
    "scale_down_count": 4,
    "overload_cpu_count": 22,
    "overload_memory_count": 10,
    "overload_network_count": 5,
    "created_at": "2026-10-12T10:16:00.000000Z"
  },
  "predictive": {
    "id": 13,
    "scheduler_type": "predictive",
    "pattern": "spike",
    "steps": 200,
    "seed": 42,
    "overload_events": 9,
    "overload_rate": 4.5,
    "avg_cpu": 52.1,
    "avg_memory": 41.5,
    "avg_network": 34.2,
    "avg_capacity": 6.8,
    "total_cost": 1360.0,
    "scale_up_count": 6,
    "scale_down_count": 3,
    "overload_cpu_count": 7,
    "overload_memory_count": 3,
    "overload_network_count": 1,
    "created_at": "2026-10-12T10:16:02.000000Z"
  },
  "r_overload_events": 28,
  "r_overload_rate": 14.0,
  "r_avg_cpu": 58.45,
  "r_total_cost": 1280.0,
  "r_scale_up": 9,
  "r_scale_down": 4,
  "p_overload_events": 9,
  "p_overload_rate": 4.5,
  "p_avg_cpu": 52.1,
  "p_total_cost": 1360.0,
  "p_scale_up": 6,
  "p_scale_down": 3
}
```

#### Error: `404 Not Found`
*(Returned when no matching evaluation exists)*
```json
{
  "message": "No evaluation results found. Run /api/evaluation/run/ first."
}
```

#### Example Usage
```bash
curl -X GET "http://localhost:8000/api/evaluation/comparison/?pattern=spike"
```

---

## 6. Anomaly API

Endpoints for monitoring multivariate anomaly detection events identified during scheduler runs (using both Z-score and Isolation Forest detectors).

### `GET /api/anomaly/logs/`

Retrieves a list of logged anomaly detection check points (up to 500 recent entries).

#### Request
- **Headers:** `Accept: application/json`

#### Response: `200 OK`
```json
[
  {
    "id": 1,
    "time_step": 45,
    "cpu_usage": 95.8,
    "memory_usage": 89.2,
    "network_io": 78.4,
    "is_anomaly": true,
    "z_score_flag": true,
    "iforest_flag": true,
    "pattern": "spike",
    "scheduler_type": "predictive",
    "created_at": "2026-10-12T10:32:00.000000Z"
  },
  {
    "id": 2,
    "time_step": 46,
    "cpu_usage": 42.1,
    "memory_usage": 38.0,
    "network_io": 25.4,
    "is_anomaly": false,
    "z_score_flag": false,
    "iforest_flag": false,
    "pattern": "spike",
    "scheduler_type": "predictive",
    "created_at": "2026-10-12T10:32:00.000000Z"
  }
]
```

#### Example Usage
```bash
curl -X GET http://localhost:8000/api/anomaly/logs/
```

---

### `GET /api/anomaly/summary/`

Returns aggregated anomaly detection statistics across all logged scheduler execution steps, including detection frequencies per algorithm and scheduler type.

#### Request
- **Headers:** `Accept: application/json`

#### Response: `200 OK`
```json
{
  "total_checked": 1200,
  "total_anomalies": 48,
  "anomaly_rate": 4.0,
  "z_score_flags": 39,
  "iforest_flags": 45,
  "predictive_entries": 600,
  "reactive_entries": 600
}
```

#### Example Usage
```bash
curl -X GET http://localhost:8000/api/anomaly/summary/
```
