# Phase 4 Plan — Predictive Autoscaling on Kubernetes

**Goal:** serve the Phase 3 CNN-BiLSTM from an API inside a Kubernetes
cluster, forecast each workload's demand, and scale it **before** load
arrives. Then show, on workloads replayed from real traces, that it leaves
less demand unmet than the standard reactive autoscaler (HPA) at similar cost.

The detailed stages, API contract, safety modes and acceptance criteria are in
[PHASE_4_REFERENCE.md](PHASE_4_REFERENCE.md). This page is the short plan.

## 1. Is the idea good?

Yes. Forecasting service + metrics pipeline + scaler is how predictive
autoscaling is built in practice and in the literature
([Kumar, Verma & Buyya, 2026](https://arxiv.org/abs/2606.07046)). Five changes
make it work and keep it defensible:

1. **Forecast per Deployment, not per container.** Pods are replaced all the
   time; what you scale is a Deployment's replica count. Aggregate pod metrics
   per Deployment and forecast that series.
2. **One global model for every Deployment.** Phase 3 already trains one model
   on many VMs with per-window normalisation, which is exactly what this needs.
   Don't train a model per container.
3. **Close the unit and interval gap.** Bitbrains is VM CPU % every 5 minutes;
   Kubernetes reports pod CPU in millicores every 15–60 s. Resample to a fixed
   step (start with 1 min), express usage as % of the Deployment's CPU
   requests, then fine-tune on data recorded from your own cluster.
4. **Shadow mode first, reactive fallback always.** First log forecasts and
   would-be decisions without acting. Then let the forecast drive scaling,
   with the normal HPA kept as a floor (practice recommended by most
   predictive-scaling write-ups).
5. **Make scaling matter in the test.** If each container just burns CPU on its
   own, adding replicas changes nothing. Send **requests through a Service** so
   new replicas share the work (section 4).

## 2. Architecture

```mermaid
flowchart LR
  subgraph Cluster
    LG[Load generator<br/>replays Bitbrains traces] -->|HTTP requests| SVC[Service]
    SVC --> D1[Deployment A<br/>worker pods]
    SVC2[Service] --> D2[Deployment B<br/>worker pods]
    D1 & D2 -->|CPU, memory, requests| PROM[(Prometheus<br/>cAdvisor + app metrics)]
    PROM -->|last 64 steps per Deployment| FC[Forecaster API<br/>FastAPI + CNN-BiLSTM]
    FC -->|predicted_demand, p90| PROM
    PROM --> KEDA[KEDA ScaledObject<br/>or custom controller]
    KEDA -->|replicas| D1 & D2
    HPA[Reactive HPA<br/>floor / fallback] -.-> D1 & D2
  end
  PROM --> GRAF[Grafana + experiment logger]
```

| Component | Choice | Notes |
|---|---|---|
| Cluster | `kind` or `k3d` on a laptop; `minikube` also fine | Needs `metrics-server`. |
| Metrics | Prometheus (kube-prometheus-stack) | cAdvisor gives per-pod CPU; scrape every 15 s. |
| Forecaster | FastAPI service wrapping `model/inference.py` | Every 60 s: query Prometheus for each Deployment's last 64 steps, forecast, export `predicted_cpu_p50/p90` as Prometheus metrics. |
| Scaler | KEDA Prometheus scaler on `predicted_cpu_p90` | Query, threshold, `scaleTargetRef` ([KEDA docs](https://keda.sh/docs/2.15/scalers/prometheus/)). Alternative: your own controller that patches `spec.replicas`. |
| Fallback | Standard HPA on CPU | Same formula Phase 3's reactive scheduler uses: ⌈replicas × current / target⌉ ([HPA docs](https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale/)). |
| Dashboards | Grafana | Demand, forecast, replicas, latency per Deployment. |

The Phase 3 simulator maps directly onto this:

| Phase 3 | Phase 4 |
|---|---|
| capacity units | replicas |
| demand | CPU requested by traffic |
| start-up delay | pod start time |
| unmet demand | requests over the latency target or failed |

## 3. Forecaster service (what to build)

- `POST /forecast` `{deployment, history}` → P50/P90 for the next 5 steps
  (reuse `predict_interval`).
- A background loop that, for each Deployment labelled
  `predictive-scaling: enabled`:
    1. queries Prometheus
    2. builds the 64-step history
    3. forecasts
    4. exports `predicted_cpu_p90{deployment=…}`
    5. logs the forecast for later scoring
- `GET /health`, `GET /metrics` (Prometheus format).
- Modes from the reference doc: **shadow** (export metrics, do not scale),
  **active** (KEDA uses them).
- Retraining: a nightly job that appends recorded cluster data to the training
  pool and fine-tunes. Report accuracy before and after.

## 4. Workload simulator containers

Two pieces, so that scaling has a real effect:

1. **Worker app** (the Deployment being scaled): a small Python HTTP server.
   Each request does a fixed amount of CPU work (e.g. a hashing loop for
   ~20 ms) and returns. Throughput per pod is limited, so more replicas means
   more capacity.
2. **Load generator** (separate pod): a Python script that sends requests at a
   rate that follows a schedule. Scenarios:

| Scenario | Request rate follows | Tests |
|---|---|---|
| Trace replay | A Bitbrains VM's CPU %, compressed in time (5 min → 30 s) | Realism; the main result. |
| Daily cycle | Smooth sine over the run | Easy case; should be near-perfect. |
| Step / flash crowd | Sudden ×3 jump | Where reactive scaling fails and the margin matters. |
| Ramp | Slow linear increase | Forecast of a trend. |
| Noise | Random bursts | Should not cause flapping. |

Use several different Bitbrains VMs for trace replay, including ones the
model never trained on, and fix random seeds so runs repeat.

## 5. How to prove it works

Run each scenario with three scalers on the same replayed traffic, ≥ 5 runs
each:

1. HPA only (reactive)
2. Predictive (CNN-BiLSTM P90 via KEDA)
3. Predictive + HPA floor

| Measure | Why |
|---|---|
| Requests over the latency target (e.g. p95 > 200 ms) or failed | Service quality; the Phase 4 version of "unmet demand". |
| Pod-minutes | Cost. |
| Scale actions per hour | Stability (no flapping). |
| Forecast MAE online vs persistence | Does the model still beat naive in the cluster? |
| Time from load rise to new capacity ready | Shows the lead time forecasting buys. |

Report means with confidence intervals across runs, and the same
cost-vs-violations trade-off plot as Phase 3.

## 6. Checklist (November 2026)

**Before starting (1 Nov, after the Phase 3 review):**

- [ ] Freeze the Phase 3 model artifacts and results.
- [ ] Decide `kind` vs `k3d`; install Prometheus, KEDA, metrics-server.

**Week 1 (2–8 Nov) — plumbing:**

- [ ] Forecaster API serving P50/P90; plan on P90 in the Phase 3 simulator first.
- [ ] Worker app + load generator images; trace-replay mode.
- [ ] Forecaster API container in **shadow** mode; Grafana dashboard.
- [ ] Verify recorded per-Deployment series look like Bitbrains after resampling.

**Week 2 (9–15 Nov) — scaling:**

- [ ] KEDA ScaledObject on `predicted_cpu_p90`; HPA fallback.
- [ ] Measure pod start time; set the forecast horizon to cover it.
- [ ] Run the scenario matrix; collect metrics.

**Week 3 (16–22 Nov) — live experiments:**

- [ ] Fine-tune on recorded cluster data; compare before and after.
- [ ] Results tables, plots, demo recording; update docs.

**Week 4 (23–30 Nov) — write-up:**

- [ ] Research paper, final report and viva preparation.

## 7. Risks

| Risk | Mitigation |
|---|---|
| Model trained on 5-min VM data mis-reads 1-min pod data | Per-window normalisation helps; fine-tune on cluster data; keep shadow mode until accuracy beats persistence. |
| Laptop cluster too small for many replicas | Small CPU requests (e.g. 100m) and a short request-work time. |
| Pod start time too short to show a benefit | Add a start-up delay (readiness probe wait) to mimic VM boot, and report it. |
| Flapping | Same scale-down stabilisation as Phase 3 (and HPA's default 5-minute window). |

## References

- Kumar, Verma, Buyya — [Predictive Autoscaling in Cloud-Native and Federated Cloud-Edge Computing Environments: A Taxonomy and Future Directions](https://arxiv.org/abs/2606.07046) (arXiv, June 2026)
- Kubernetes — [Horizontal Pod Autoscaling](https://kubernetes.io/docs/tasks/run-application/horizontal-pod-autoscale/)
- KEDA — [Prometheus scaler](https://keda.sh/docs/2.15/scalers/prometheus/)
