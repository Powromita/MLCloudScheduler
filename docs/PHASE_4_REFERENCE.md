# Phase 4 Reference: Live Predictive Scaling (detailed specification)

> The short plan is [PHASE_4_PLAN.md](PHASE_4_PLAN.md). This file keeps the detailed stages, API contract, safety modes and acceptance criteria.

## Purpose

Phase 4 demonstrates that the Phase 3 forecasting models can consume live
resource measurements and make useful scale-up and scale-down decisions.

The first implementation should be a controlled demonstration, not an
unrestricted production autoscaler. The system must prove:

1. It can collect current resource usage.
2. It can build the same four-resource input contract used in Phase 3.
3. It can forecast the next five intervals.
4. It can compare predictions with later observations.
5. It can recommend or apply safe scale-up and scale-down actions.
6. It can record enough evidence to evaluate accuracy and scaling behavior.

The four resource channels remain:

```text
CPU usage
Memory usage
Network I/O
Disk I/O
```

The model operates on normalized values in the range `[0, 100]`.

---

## Phase 4 delivery stages

| Stage | Description | Scaling enabled |
| --- | --- | --- |
| 4.1 | Containerized live-demo environment | No |
| 4.2 | Live metrics collection and inference | No |
| 4.3 | Shadow decisions and forecast evaluation | No |
| 4.4 | Docker dry-run scaling demonstration | No, recommendations only |
| 4.5 | Kubernetes read-only integration | No |
| 4.6 | Kubernetes canary scaling | Restricted |
| 4.7 | Production hardening | Only after approval |

Do not skip shadow mode. It is the main protection against incorrect units,
bad thresholds, stale metrics, forecast drift, and scaling oscillation.

---

# Part A: Docker demonstration

## A.1 Goal

The Docker version provides a reproducible local demonstration without
requiring a Kubernetes cluster. It should show:

```text
Workload generator
        ↓
Metrics collector
        ↓
Feature builder
        ↓
ML inference service
        ↓
Scaling policy
        ↓
Docker resource recommendation
```

Docker is suitable for proving the model and policy flow. Docker Compose does
not provide Kubernetes-style replica orchestration, so the initial Docker
version should report recommended capacity and optionally restart or scale
demo containers only when explicitly enabled.

## A.2 Recommended Docker services

Add a separate Phase 4 Compose profile rather than changing the existing
development stack:

```text
ml-scheduler-api
    Existing Django API and dashboard

inference-service
    Loads the selected artifact from models/
    Exposes /health, /predict, and /metrics

workload-generator
    Generates controlled CPU, memory, network, and disk demand
    Supports increasing, decreasing, burst, and steady scenarios

metrics-store
    Stores timestamped observations and predictions
    Prometheus is preferred; SQLite/PostgreSQL is acceptable for a demo

scaling-controller
    Applies the policy in shadow, dry-run, or active mode

demo-target
    Containerized workload whose desired capacity is controlled by the demo
```

The existing frontend can display:

- Current resource usage.
- Five-step forecast.
- Prediction error after actual observations arrive.
- Current desired capacity.
- Recommended scale-up or scale-down action.
- Action reason and policy threshold.
- Shadow-mode versus actual action.

## A.3 Docker operating modes

The controller must support explicit modes:

### Shadow mode

```text
Collect metrics
Run predictions
Calculate decisions
Log decisions
Do not change capacity
```

### Dry-run mode

```text
Collect metrics
Run predictions
Calculate decisions
Display the Docker action that would be taken
Do not change capacity
```

### Demo-active mode

```text
Collect metrics
Run predictions
Apply bounded changes to the demo target
Record every action
```

The default mode must be `shadow`.

## A.4 Docker API contract

The inference service should expose an interface similar to:

```http
GET /health
GET /model/status
POST /predict
POST /evaluate
GET /metrics
```

Example request:

```json
{
  "target": "demo-worker",
  "history": [
    {
      "timestamp": "2026-10-16T10:10:00Z",
      "cpu_usage": 42.1,
      "memory_usage": 60.2,
      "network_io": 22.7,
      "disk_io": 18.4
    }
  ],
  "model": "combined"
}
```

Example response:

```json
{
  "model": "combined",
  "window_size": 20,
  "forecast_horizon": 5,
  "forecast": {
    "cpu": [45.1, 47.2, 49.8, 51.4, 54.0],
    "memory": [60.8, 61.2, 62.1, 63.0, 63.7],
    "network": [25.1, 27.8, 29.0, 30.4, 32.2],
    "disk": [19.4, 20.0, 20.8, 21.1, 22.0]
  },
  "generated_at": "2026-10-16T10:10:05Z",
  "model_version": "phase4-demo-001"
}
```

## A.5 Docker resource simulation

Use repeatable demand scenarios:

1. Steady load.
2. Gradual increase.
3. Gradual decrease.
4. Sudden burst.
5. Burst followed by recovery.
6. Memory-heavy workload.
7. Network-heavy workload.
8. Disk-heavy workload.
9. Mixed-resource workload.

Each scenario should define:

```text
scenario name
duration
expected demand profile
minimum capacity
maximum capacity
initial capacity
scaling thresholds
cooldowns
```

The generator should emit the same normalized four-resource observations used
by the model. A separate adapter should translate container statistics into
those normalized values when using real Docker containers.

## A.6 Docker scaling policy

A first policy can use:

```text
Scale up when:
  any resource forecast is above 70%
  for two consecutive evaluations

Scale down when:
  CPU and memory forecasts are below 35%
  for five consecutive evaluations
  and no recent scale-up occurred
```

The policy must also enforce:

```text
minimum capacity
maximum capacity
scale step limit
scale-up cooldown
scale-down cooldown
missing-data timeout
model failure fallback
```

Network and disk should be able to trigger scale-up, but scale-down should
normally require CPU and memory to remain low as well. This avoids removing
capacity while I/O pressure is still recovering.

## A.7 Docker demonstration evidence

For every scenario, save:

- Input observations.
- Model version.
- Forecasts.
- Later actual observations.
- Absolute and percentage prediction errors.
- Recommended action.
- Applied action, if active mode is enabled.
- Capacity over time.
- Overload periods.
- Resource waste.
- Scaling action count.
- Scale-up delay.
- Scale-down delay.

The dashboard or exported report should include:

```text
actual versus forecast charts
capacity versus demand charts
scale-up and scale-down markers
prediction error by resource
prediction error by horizon
SLA/overload summary
```

## A.8 Docker acceptance criteria

The Docker phase is ready for demonstration when:

```text
[ ] docker compose starts the complete Phase 4 demo
[ ] default controller mode is shadow
[ ] all four resources are collected and normalized
[ ] all four models can be selected
[ ] forecasts contain five values for every resource
[ ] predictions are compared with later observations
[ ] model failures do not trigger unsafe scaling
[ ] minimum and maximum capacity are enforced
[ ] scale-up and scale-down decisions are auditable
[ ] at least five repeatable scenarios have been executed
[ ] results are exportable for the Phase 4 report
```

---

# Part B: Kubernetes integration

## B.1 Goal

The Kubernetes version demonstrates the same pipeline against a real cluster:

```text
Kubernetes workload
        ↓
Prometheus / Metrics Server
        ↓
Kubernetes metrics adapter
        ↓
Feature builder
        ↓
ML inference
        ↓
Policy guardrails
        ↓
Deployment replica decision
```

The first Kubernetes implementation should control a test Deployment in a
dedicated namespace. It should not immediately control production workloads.

## B.2 Kubernetes prerequisites

Use a local cluster for the first implementation:

- Minikube
- Kind
- Docker Desktop Kubernetes

Install or enable:

- Metrics Server for basic resource metrics.
- Prometheus for historical time-series queries.
- Grafana optionally for visual dashboards.
- Kubernetes Python client or an operator framework.

Prometheus is preferred because the model requires a history window and the
Phase 4 evaluation requires later actual values.

## B.3 Kubernetes components

Recommended components:

```text
predictive-scaler namespace

metrics-adapter
    Reads Prometheus metrics and normalizes them

inference-service
    Loads models/ artifacts and returns forecasts

scaling-policy
    Applies thresholds, cooldowns, and capacity limits

scaling-controller
    Reads target workload state and updates replicas

evaluation-store
    Stores observations, predictions, errors, and decisions

dashboard
    Displays live and historical Phase 4 evidence
```

The first controller may be a periodically running Python worker. A custom
Kubernetes operator is a later improvement, not a prerequisite.

## B.4 Kubernetes target resource

Start with a Deployment:

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: demo-worker
  namespace: predictive-scaling-demo
spec:
  replicas: 2
  selector:
    matchLabels:
      app: demo-worker
  template:
    metadata:
      labels:
        app: demo-worker
    spec:
      containers:
        - name: worker
          image: phase4-demo-worker:latest
          resources:
            requests:
              cpu: "100m"
              memory: "128Mi"
            limits:
              cpu: "500m"
              memory: "512Mi"
```

The controller should update only the Deployment replica count during the
initial demonstration.

## B.5 Custom resource for future operator mode

After the worker-based controller is stable, define a custom resource:

```yaml
apiVersion: mlcloudscheduler.example.com/v1
kind: PredictiveScaler
metadata:
  name: demo-worker-scaler
  namespace: predictive-scaling-demo
spec:
  targetRef:
    apiVersion: apps/v1
    kind: Deployment
    name: demo-worker
  model: combined
  mode: shadow
  minReplicas: 2
  maxReplicas: 10
  evaluationIntervalSeconds: 60
  scaleUpThreshold: 70
  scaleDownThreshold: 35
  scaleUpConfirmationPeriods: 2
  scaleDownConfirmationPeriods: 5
  scaleUpCooldownSeconds: 180
  scaleDownCooldownSeconds: 300
```

## B.6 Kubernetes metrics mapping

Kubernetes and Prometheus values will not automatically match the Phase 3
contract. Implement and test an explicit mapping:

| Model resource | Example cluster source | Normalized value |
| --- | --- | --- |
| CPU | container CPU usage / CPU limit | percentage |
| Memory | working set / memory limit | percentage |
| Network | receive + transmit rate | normalized percentage |
| Disk | read + write rate | normalized percentage |

CPU and memory percentages can be calculated from requests or limits, but the
choice must remain consistent. Network and disk require a reference capacity
or a training-time normalization strategy. Record the selected strategy in
every evaluation result.

## B.7 Kubernetes safety modes

The controller must support:

### Shadow mode

Make no Kubernetes changes. Log what would have happened.

### Dry-run mode

Use Kubernetes API dry-run support where possible and log the proposed patch.

### Canary mode

Apply bounded scaling only in a dedicated test namespace.

### Active mode

Allow scaling only after shadow and canary results meet the acceptance
criteria.

The default remains `shadow`.

## B.8 HPA coordination

Do not allow the predictive controller and HPA to independently change the
same Deployment. They can continuously fight each other.

For the first demonstration, choose one:

1. Disable HPA and let the predictive controller own replicas.
2. Keep HPA in observation-only mode while the predictive controller runs.
3. Use the predictive system to modify a single coordinated autoscaling
   policy.

The recommended first option is to disable HPA for the demo Deployment and
use explicit controller limits.

## B.9 Kubernetes failure behavior

If any of these occur:

- Prometheus unavailable.
- Metrics are stale.
- Fewer than 20 history points are available.
- Model artifact is missing.
- Inference returns invalid values.
- Kubernetes API update fails.
- Model confidence is below the configured threshold.

Then the controller must:

```text
not scale up or down from invalid input
record the failure
expose a health signal
retain the last safe replica count
optionally fall back to a simple threshold policy
```

The fallback policy must be explicit and visible in logs.

## B.10 Kubernetes acceptance criteria

The Kubernetes phase is ready for a controlled demonstration when:

```text
[ ] A local cluster can be created reproducibly
[ ] Prometheus metrics are available
[ ] Metrics are converted into the four-resource model contract
[ ] The inference service loads a versioned model artifact
[ ] Shadow decisions are recorded without changing replicas
[ ] Forecasts are compared with later observations
[ ] A test Deployment can be scaled in canary mode
[ ] Minimum and maximum replicas are enforced
[ ] Cooldowns prevent oscillation
[ ] HPA ownership is explicitly resolved
[ ] Missing metrics and model failures are safe
[ ] Scaling actions and reasons are auditable
[ ] Results can be exported for the project report
```

---

# Part C: Accuracy and scaling evaluation

## C.1 Prediction metrics

Report these metrics separately for CPU, memory, network, and disk:

- MAE.
- RMSE.
- R².
- sMAPE.
- P95 absolute error.

Report them separately for forecast horizons one through five.

Compare against:

1. Persistence baseline.
2. Moving-average baseline.
3. GBR.
4. LSTM.
5. ARIMA.
6. Combined model.

Use time-series holdout or rolling-origin evaluation. Do not use random
cross-validation that mixes future rows into the training data.

## C.2 Scaling metrics

Measure:

- Overload event count.
- Total overload duration.
- SLA violation rate.
- Scale-up detection delay.
- Emergency scale-up count.
- Scale-down delay.
- Average replica count.
- Peak replica count.
- Resource cost proxy.
- Number of scaling actions.
- Oscillation count.
- False scale-up count.
- False scale-down count.

Compare:

```text
reactive threshold policy
predictive policy
predictive policy with fallback
```

Both policies must receive the same workload and start with the same
capacity.

## C.3 Decision quality

A forecast can have a good average error and still be poor for autoscaling.
Also measure event-focused behavior:

- Did the model predict an upcoming overload?
- Did it predict the correct resource?
- Did it scale up early enough?
- Did it avoid scaling up for harmless noise?
- Did it scale down only after demand was stable?

Create a confusion matrix for overload prediction:

```text
                      Actual overload
                   No                 Yes
Predicted no       true negative      false negative
Predicted yes      false positive     true positive
```

## C.4 Suggested demonstration target

For the initial project demonstration, use goals rather than unsupported
guarantees:

```text
Prediction:
  outperform persistence on the majority of resources and horizons
  report stable results across multiple time windows

Scaling:
  reduce overload duration versus the reactive baseline
  avoid excessive scaling actions
  remain within replica/capacity bounds
  avoid sustained oscillation

Reliability:
  no unsafe action on stale or invalid metrics
  all decisions have an explanation and timestamp
```

The exact thresholds should be selected after Phase 3 evaluation and recorded
before the final Phase 4 comparison.

---

# Part D: Suggested implementation order

## Milestone 1: Containerized inference

1. Add a small inference service around `model/inference.py`.
2. Mount or package the versioned contents of `models/`.
3. Add `/health`, `/model/status`, and `/predict`.
4. Add a model version to responses.
5. Add request validation and bounded output validation.

## Milestone 2: Docker live demo

1. Add a deterministic workload generator.
2. Add Docker/container metrics collection.
3. Add a metrics store.
4. Add shadow and dry-run policy modes.
5. Add actual-versus-forecast evaluation.
6. Add dashboard charts and exported results.

## Milestone 3: Kubernetes read-only mode

1. Create a local cluster.
2. Deploy a controlled target workload.
3. Install Prometheus and metrics collection.
4. Implement the Kubernetes metrics adapter.
5. Verify unit conversion and normalization.
6. Run shadow mode for representative scenarios.

## Milestone 4: Kubernetes canary mode

1. Add Kubernetes client permissions limited to the demo namespace.
2. Enforce minimum and maximum replicas.
3. Add cooldown and confirmation periods.
4. Apply bounded replica updates.
5. Compare predictive and reactive behavior.
6. Add rollback and manual disable controls.

## Milestone 5: Hardening

1. Add model and policy configuration versioning.
2. Add drift and data-quality monitoring.
3. Add structured audit logs.
4. Add alerting.
5. Add periodic retraining workflow.
6. Add model rollback.
7. Perform load, failure, and security testing.

---

# Phase 4 final deliverables

The final Phase 4 submission should contain:

```text
[ ] Docker Compose Phase 4 demo
[ ] Kubernetes manifests or Helm chart
[ ] Inference service
[ ] Metrics adapter
[ ] Scaling policy/controller
[ ] Shadow-mode logs
[ ] Docker demonstration results
[ ] Kubernetes canary results
[ ] Actual-versus-forecast plots
[ ] Scaling decision plots
[ ] Accuracy metrics
[ ] Overload/SLA metrics
[ ] Failure-mode evidence
[ ] Model and policy version information
[ ] Phase 4 setup guide
```

The central claim should be demonstrated with measurements:

> The Phase 3 model can forecast near-future multi-resource demand from live
> measurements, and the Phase 4 policy can use those forecasts to recommend or
> safely apply bounded scale-up and scale-down actions.

Avoid claiming production readiness until live data quality, drift, rollback,
permissions, and failure behavior have been tested.
