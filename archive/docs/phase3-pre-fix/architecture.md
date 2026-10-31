# Architecture Documentation: ML-Based Adaptive Cloud Resource Scheduling

> **Academic Research Project — Major Project 2026**  
> **Domain**: Autonomous Cloud Computing, Multi-Resource Workload Forecasting, Adaptive Autoscaling, Anomaly-Aware Scheduling  
> **Source Repository**: `<repo>`

---

## 1. Executive Summary & Research Context

Modern cloud compute infrastructures demand dynamic resource provisioning mechanisms capable of satisfying stringent Service Level Agreements (SLAs) while minimizing operating expenditure (OpEx) caused by resource overprovisioning. Conventional autoscalers—such as Kubernetes Horizontal Pod Autoscaler (HPA) or Amazon CloudWatch Metric Alarms—rely on **reactive threshold rules** (e.g., scaling out only after sustained CPU utilization exceeds 80%). Because virtualized and containerized environments incur non-trivial initialization latencies (typically 30–120 seconds for container startup, kernel boot, and JVM warmup), reactive autoscalers suffer from a systematic **provisioning lag**, precipitating SLA degradation, packet drops, and cascading performance failures during rapid demand surges.

The **ML-Based Adaptive Cloud Resource Scheduling** system resolves this limitation by introducing a multi-layered, proactive scheduling platform. Rather than monitoring CPU in isolation, the architecture models **four correlated resource dimensions**:
1. **CPU Utilization** ($0\% - 100\%$): High-frequency compute demand signal.
2. **Memory Consumption** ($0\% - 100\%$): Correlated demand exhibiting temporal lag relative to compute load.
3. **Network I/O Throughput** ($0\% - 100\%$): Bursty, stochastic ingress/egress load characterized by packet bursts.
4. **Disk I/O Throughput** ($0\% - 100\%$): Normalized read/write activity from the Bitbrains trace.

By coupling deep learning sequence forecasters (Bi-Layer LSTM with Cosine Annealing) and classic time-series statistical models (ARIMA with AIC grid search) into an **adaptive inverse-RMSE weighted ensemble**, alongside **dual-strategy anomaly detection** (Rolling Z-Score and Isolation Forest), the predictive scheduler anticipates overload conditions 5 time steps into the future. It preemptively provision capacity units prior to saturation while attenuating thresholds dynamically upon anomalous load divergence.

---

## 2. High-Level System Architecture

The project is structured into three primary operational tiers supported by a dedicated dataset and trace management layer:

```mermaid
flowchart TD
    subgraph ClientLayer["Frontend Presentation Tier (React 18 + Vite)"]
        Dashboard["Dashboard & Overview"]
        SimUI["Workload Simulation UI"]
        RealTraceUI["Real-World Trace Explorer"]
        TrainUI["Model Training Interface"]
        FindingsUI["Comparative Findings"]
        ModelCompUI["Live Model Comparison"]
        StatValUI["Statistical Validation (N-Runs)"]
        MetricsUI["KPI Aggregates & Radar"]
        LogsUI["Telemetry & Anomaly Logs"]
    end

    subgraph APILayer["Backend Orchestration Tier (Django 6 + DRF 3.17)"]
        APIGateway["REST API Router (/api/)"]
        AppSim["simulation/ (WorkloadRuns & Datapoints)"]
        AppSched["scheduler/ (Reactive & Predictive Runs)"]
        AppML["ml_model/ (Training, Inference, Compare)"]
        AppEval["evaluation/ (Head-to-Head Benchmarks)"]
        AppMetrics["metrics/ (KPI Summaries & Timeseries)"]
        AppAnomaly["anomaly/ (Audit Logs & Telemetry)"]
        DB[(SQLite Persistent Store: db.sqlite3)]
    end

    subgraph MLLayer["Machine Learning & Scheduling Pipeline (model/)"]
        WorkloadGen["Workload Generator (Bitbrains Trace)"]
        InferGateway["Inference Engine (Singleton Cache)"]
        GBR["GBR Forecaster (MultiOutput Regressor)"]
        LSTM["Bi-Layer LSTM (PyTorch Cosine Annealed)"]
        ARIMA["ARIMA Forecaster (Per-Channel AIC Search)"]
        Combined["Combined Forecaster (Adaptive Ensemble)"]
        AnomalyDet["Dual Anomaly Detector (Z-Score + IForest)"]
        SchedReactive["ReactiveScheduler (Threshold Cooldown)"]
        SchedPredictive["PredictiveScheduler (Proactive Fast-Path)"]
        Collector["MetricsCollector (Per-Step Telemetry)"]
        Artifacts[("Saved Model Artifacts (.pt, .pkl, .json)")]
    end

    subgraph DataLayer["Data & Cluster Traces (datasets/)"]
        BitbrainsTrace["Bitbrains GWA-T-12 (4 normalized resources)"]
    end

    %% Interactions
    ClientLayer -->|"HTTP REST (JSON / Axios)"| APIGateway
    APIGateway --> AppSim
    APIGateway --> AppSched
    APIGateway --> AppML
    APIGateway --> AppEval
    APIGateway --> AppMetrics
    APIGateway --> AppAnomaly

    AppSim <--> DB
    AppSched <--> DB
    AppML <--> DB
    AppEval <--> DB
    AppMetrics <--> DB
    AppAnomaly <--> DB

    AppSim --> WorkloadGen
    AppSched --> SchedReactive
    AppSched --> SchedPredictive
    AppML --> InferGateway
    AppML --> GBR & LSTM & ARIMA & Combined
    AppEval --> SchedReactive & SchedPredictive
    AppSched --> AnomalyDet

    SchedPredictive --> InferGateway
    SchedPredictive --> AnomalyDet
    InferGateway --> Artifacts
    GBR & LSTM & ARIMA & Combined --> Artifacts
    AnomalyDet --> Artifacts

    WorkloadGen --> BitbrainsTrace
    SchedReactive & SchedPredictive --> Collector
```

---

## 3. Layer 1: Data & Cluster Trace Ingestion (`data/`)

The data layer delivers both mathematically synthetic multi-resource workload profiles and preprocessed production cloud traces from hyperscale datacenters.

### 3.1 Mathematical Formulations of Synthetic Workloads
Located in [`workload_generator.py`](file://<repo>/model/workload_generator.py), the generator constructs multi-resource workloads across three variables: compute ($\text{cpu}(t)$), memory ($\text{mem}(t)$), and network ($\text{net}(t)$).

1. **Gradual Growth Pattern** ([`generate_gradual`](file://<repo>/model/workload_generator.py#L30-L36)):
   $$\text{cpu}(t) = \text{clip}\Big(\text{base} + \alpha \cdot t + \mathcal{N}(0, \sigma^2),\, 0,\, 100\Big)$$
   Where $\text{base}=20.0$, slope $\alpha=0.3$, and noise deviation $\sigma=2.0$. Simulates predictable organic service adoption.

2. **Spike Shock Pattern** ([`generate_spike`](file://<repo>/model/workload_generator.py#L39-L50)):
   $$\text{cpu}(t) = \text{clip}\Big(\text{base} + H \cdot \exp\left(-\frac{1}{2}\left(\frac{t - t_{\text{spike}}}{W / 2.5}\right)^2\right) + \mathcal{N}(0, \sigma^2),\, 0,\, 100\Big)$$
   Where $H=60.0$, $t_{\text{spike}}=100$, and width $W=20$. Emulates flash-sale events and sudden denial-of-service or viral load shocks.

3. **Periodic Diurnal Pattern** ([`generate_periodic`](file://<repo>/model/workload_generator.py#L53-L61)):
   $$\text{cpu}(t) = \text{clip}\Big(\text{base} + A \cdot \sin\left(\frac{2\pi t}{P}\right) + \mathcal{N}(0, \sigma^2),\, 0,\, 100\Big)$$
   Where amplitude $A=25.0$, period $P=50.0$, capturing diurnal enterprise business hours.

4. **Combined Realistic Pattern** ([`generate_combined`](file://<repo>/model/workload_generator.py#L64-L72)):
   $$\text{cpu}(t) = \text{clip}\Big(20 + 0.15t + 15\sin\left(\frac{2\pi t}{60}\right) + 35\exp\left(-\frac{1}{2}\left(\frac{t-150}{10}\right)^2\right) + \mathcal{N}(0, 2.5^2),\, 0,\, 100\Big)$$

### 3.2 Cross-Resource Correlation Derivations
Rather than generating independent random channels, realistic physical constraints bind memory and network signals to CPU load:
- **Memory Consumption Lag** ([`derive_memory_usage`](file://<repo>/model/workload_generator.py#L144-L160)):
  Memory follows compute demand with temporal lag ($\tau \approx 3$ steps) and Pearson correlation $\rho \approx 0.75$:
  $$\text{mem}(t) = \text{clip}\Big(0.7 \cdot \text{cpu}(t-3) + 0.3 \cdot \text{cpu}(t) + \mathcal{N}(0, 5^2),\, 0,\, 100\Big)$$
- **Network I/O Throughput Burstiness** ([`derive_network_io`](file://<repo>/model/workload_generator.py#L162-L179)):
  Network exhibits proportional bandwidth consumption augmented by stochastic Poisson packet bursts:
  $$\text{net}(t) = \text{clip}\Big(0.9 \cdot \text{cpu}(t) + S(t) + \mathcal{N}(0, 8^2),\, 0,\, 100\Big)$$
  $$S(t) = \text{Poisson}(\lambda=0.05) \cdot \text{Uniform}(15, 40)$$

### 3.3 Real-World Production Trace
The system uses the Bitbrains GWA-T-12 fastStorage trace through
[`data/bitbrains_loader.py`](file://<repo>/data/bitbrains_loader.py).
The loader reads the checked-in 11-column source trace, normalizes CPU,
memory, network, and disk activity to four channels in the range `[0, 100]`,
and returns a contiguous workload slice for simulation and training.

---

## 4. Layer 2: Machine Learning & Forecasting Pipeline (`model/`)

The core machine learning layer is built around a unified sliding-window matrix construction:
- **Input Window ($W$)**: $20$ consecutive time steps across $3$ resource features $= (20 \times 3) = 60$ scalar features.
- **Forecast Horizon ($H$)**: $5$ future steps across $3$ resource features $= (5 \times 3) = 15$ predicted scalar targets.

```mermaid
flowchart LR
    subgraph InputMatrix["Sliding Window Ingestion (t-19 to t)"]
        W_CPU["CPU Series [t-19 ... t]"]
        W_MEM["Memory Series [t-19 ... t]"]
        W_NET["Network Series [t-19 ... t]"]
        MatrixForm["Tensor Shape: (B, 20, 3)"]
    end

    subgraph Preprocessing["Normalization & Scaling"]
        Scaler["MinMaxScaler fit_transform()"]
        FlatVector["Flattened Vector (60 dims)"]
    end

    subgraph ModelPool["Forecasting Candidates"]
        direction TB
        GBR_M["Multi-Output GBR (200 Trees, Depth 5)"]
        LSTM_M["Bi-Layer LSTM (Hidden 128 + BatchNorm)"]
        ARIMA_M["Per-Channel ARIMA (Auto AIC Grid Search)"]
    end

    subgraph EnsembleWeighting["Adaptive Inverse-RMSE Ensemble"]
        WeightsCalc["Compute w_lstm_r and w_arima_r based on per-resource error"]
        EnsembleCombine["Combined: w_lstm * LSTM + w_arima * ARIMA"]
    end

    subgraph TargetForecast["Multi-Step Horizon (t+1 to t+5)"]
        OutTensor["Predicted Output: (5, 3) [CPU, Memory, Network]"]
        InvScaler["inverse_transform() & clip(0, 100)"]
    end

    W_CPU & W_MEM & W_NET --> MatrixForm
    MatrixForm --> Scaler
    Scaler --> FlatVector
    FlatVector --> GBR_M
    Scaler --> LSTM_M
    MatrixForm --> ARIMA_M

    LSTM_M --> EnsembleWeighting
    ARIMA_M --> EnsembleWeighting
    EnsembleWeighting --> EnsembleCombine

    GBR_M -.->|"Direct Inference Baseline"| OutTensor
    EnsembleCombine -->|"Primary Inference Path"| OutTensor
    OutTensor --> InvScaler
```

### 4.1 Gradient Boosting Regressor (GBR)
- **File**: [`train_gbr.py`](file://<repo>/model/train_gbr.py)
- **Architecture**: [`GradientBoostingRegressor`](file://<repo>/model/train_gbr.py#L119-L125) wrapped within [`MultiOutputRegressor`](file://<repo>/model/train_gbr.py#L126).
- **Hyperparameters**: `n_estimators=200`, `max_depth=5`, `learning_rate=0.05`, `subsample=0.8`, `random_state=42`.
- **I/O Mapping**: Input $\mathbf{x} \in \mathbb{R}^{60}$ (flattened $20 \times 3$), Output $\mathbf{y} \in \mathbb{R}^{15}$ (flattened $5 \times 3$).
- **Role**: Provides a rapid, non-deep-learning baseline with fast inference speed.
- **Artifacts**: `saved_models/gbr_model.pkl`, `saved_models/scaler.pkl`, `saved_models/gbr_meta.json`.

### 4.2 Deep Bi-Layer LSTM Forecaster
- **File**: [`lstm_model.py`](file://<repo>/model/lstm_model.py)
- **Architecture**:
  1. Input layer: $(\text{Batch}, 20, 3)$
  2. `nn.LSTM`: `input_size=3`, `hidden_size=128`, `num_layers=2`, `dropout=0.2`, `batch_first=True`
  3. Feature Slicing: Final hidden vector $\mathbf{h}_{20} \in \mathbb{R}^{128}$
  4. Regularization: `nn.BatchNorm1d(128)`
  5. Dense Layer 1: `nn.Linear(128, 64)` $\to$ `nn.ReLU()` $\to$ `nn.Dropout(0.15)`
  6. Dense Projection: `nn.Linear(64, 15)`
  7. Output Reshape: $(\text{Batch}, 5, 4)$
- **Optimization**: Adam (`lr=0.001`, `weight_decay=1e-5`), `nn.MSELoss()`, gradient norm clipping ($1.0$).
- **Learning Rate Schedule**: Cosine Annealing with Warm Restarts (`CosineAnnealingWarmRestarts`, $T_0=30$, $T_{\text{mult}}=2$).
- **Early Stopping**: Early stop after 30 consecutive epochs without validation MSE loss improvement.
- **Artifacts**: `saved_models/lstm_model.pt`, `saved_models/lstm_scaler.pkl`, `saved_models/lstm_meta.json`.

### 4.3 Statistical ARIMA Forecaster
- **File**: [`arima_model.py`](file://<repo>/model/arima_model.py)
- **Architecture**: Independent univariate ARIMA models fitted per resource dimension $r \in \{\text{cpu}, \text{memory}, \text{network}\}$.
- **Order Selection**: Automatic Akaike Information Criterion (AIC) exhaustive grid search across parameter space:
  $$p \in [0, 3], \quad d \in [0, 1], \quad q \in [0, 3]$$
- **Validation**: Walk-forward rolling validation evaluating 1-step to 5-step projections.
- **Handling Inconsistencies**: Suppresses `ConvergenceWarning` from non-stationary combinations; returns persistence fallback $y_{t+h} = y_t$ if estimation fails.
- **Artifacts**: `saved_models/arima_meta.json`, `saved_models/arima_history.pkl`.

### 4.4 Adaptive Hybrid Ensemble (Combined Forecaster)
- **File**: [`combined_model.py`](file://<repo>/model/combined_model.py)
- **Concept**: Neither pure deep learning nor pure statistical modeling universally outperforms across all workloads and resource types. Deep LSTM handles volatile non-linear CPU spikes, whereas ARIMA effectively models trending memory signals.
- **Weighting Mechanism**: Per-resource inverse-RMSE weighting derived during offline validation:
  $$\forall r \in \{\text{cpu}, \text{mem}, \text{net}\}: \quad w_{\text{lstm}, r} = \frac{\frac{1}{\text{RMSE}_{\text{lstm}, r}}}{\frac{1}{\text{RMSE}_{\text{lstm}, r}} + \frac{1}{\text{RMSE}_{\text{arima}, r}}}, \quad w_{\text{arima}, r} = 1 - w_{\text{lstm}, r}$$
- **Multi-Step Prediction Combination**:
  $$\hat{\mathbf{y}}_{\text{combined}, r}(t+h) = w_{\text{lstm}, r} \cdot \hat{\mathbf{y}}_{\text{lstm}, r}(t+h) + w_{\text{arima}, r} \cdot \hat{\mathbf{y}}_{\text{arima}, r}(t+h)$$
- **Artifacts**: `saved_models/combined_meta.json`.

### 4.5 Dual-Strategy Anomaly Detection Subsystem
- **File**: [`anomaly_detector.py`](file://<repo>/model/anomaly_detector.py)
- **Dual Pipeline**:
  1. **Rolling Z-Score** (Temporal Local Context):
     $$Z_r(t) = \frac{|x_r(t) - \mu_{\text{roll}, r}|}{\sigma_{\text{roll}, r} + 10^{-8}}, \quad \text{window}=30, \quad \theta_Z = 3.0$$
     Flags sudden high-frequency surges deviating $>3\sigma$ from recent baseline.
  2. **Isolation Forest** (Structural 4-D Feature Outlier):
     `IsolationForest(n_estimators=200, contamination=0.05, random_state=42)`.
     Isolates unusual combinations in 3D resource space (e.g., abnormally low CPU with maxed network I/O, indicating DDoS reflection).
- **Ensemble OR-Gate**:
  $$\text{IsAnomaly}(t) = \mathbb{I}\left(\max_{r} Z_r(t) > \theta_Z\right) \;\lor\; \mathbb{I}\left(\text{IForestScore}(x(t)) == -1\right)$$
- **Feedback to Scheduler**: When flagged, signals the scheduler to lower provisioning headroom by $10\%$.
- **Artifacts**: `saved_models/anomaly_iforest.pkl`, `saved_models/anomaly_meta.json`.

### 4.6 Unified Inference Gateway & Artifact Persistence
- **File**: [`inference.py`](file://<repo>/model/inference.py)
- **API**: [`predict(model_type, window)`](file://<repo>/model/inference.py#L72-L131) and [`predict_all(window)`](file://<repo>/model/inference.py#L134-L142).
- **Optimization**: Singleton memory caching ([`_models`](file://<repo>/model/inference.py#L23)) ensures PyTorch weights and scikit-learn models are loaded into RAM once, preventing disk thrashing during high-throughput per-step simulation loops. Cache invalidation is triggered on model retraining via [`invalidate_cache()`](file://<repo>/model/inference.py#L160-L170).

---

## 5. Scheduler Decision Logic & Control Loop

Resource allocation capacity is measured in discrete integer capacity units ($C \in [C_{\min}, C_{\max}]$, default $[1, 20]$). Each unit delivers $\text{CAPACITY\_PER\_UNIT} = 10.0$ workload units at $100\%$ saturation.

```mermaid
flowchart TD
    StartStep["Telemetry Ingestion at Step t - Load: CPU, Memory, Network"]

    subgraph ReactivePath["Reactive Scheduler Loop"]
        CalcUtilR["Compute Current Utilizations: cpu%, mem%, net% relative to C*10"]
        CheckOverloadR{"Any Resource Exceeds: CPU > 80% OR Mem > 80% OR Net > 85% ?"}
        IncrOverloadCount["overload_counter++ and low_counter = 0"]
        CheckConsecUp{"overload_counter >= 2 ?"}
        ScaleUpR["Scale Out: C = min(C + 1, C_max) - Reset overload_counter = 0"]
        CheckAllLowR{"ALL Resources Low: CPU < 40% AND Mem < 40% AND Net < 40% ?"}
        IncrLowCount["low_counter++ and overload_counter = 0"]
        CheckConsecDown{"low_counter >= 5 ?"}
        ScaleDownR["Scale In: C = max(C - 1, C_min) - Reset low_counter = 0"]
        HoldR["Hold Capacity C"]
    end

    subgraph PredictivePath["Predictive Scheduler Loop"]
        StoreHist["Append to History Window: cpu%, mem%, net%"]
        CheckFastPath{"Rate of Change Check: Second Derivative Accel > 15% Cap?"}
        FastScaleUp["Fast-Path Spike Scale-Up! C = min(C + 1, C_max) - Trigger: spike_fast_path"]
        CheckAnomaly{"Anomaly Detection: Z-Score OR IForest Alert?"}
        LowerThresholds["Safety Margin Activated: Thresholds Attenuated by 10% - CPU: 58.5%, Mem: 58.5%, Net: 63%"]
        StandardThresholds["Standard Proactive Thresholds: CPU: 65%, Mem: 65%, Net: 70%"]
        RunForecast["Forecast 5 Steps Ahead via Combined Model: Y_hat = cpu(1..5), mem(1..5), net(1..5)"]
        CheckAnyForecast{"ANY Forecast Step Exceeds Threshold: max(Y_hat_r) > Thresh_r ?"}
        PredictiveScaleUp["Proactive Scale-Up! C = min(C + 1, C_max) - Set cooldown = 3 steps"]
        CheckAllForecastLow{"ALL Forecast Steps < 30% ?"}
        PredictiveScaleDown["Conserved Scale-Down: C = max(C - 1, C_min) - Set cooldown = 3 steps"]
        PredictiveHold["Hold Capacity C"]
    end

    StartStep --> CalcUtilR & StoreHist

    CalcUtilR --> CheckOverloadR
    CheckOverloadR -- Yes --> IncrOverloadCount
    IncrOverloadCount --> CheckConsecUp
    CheckConsecUp -- Yes --> ScaleUpR
    CheckConsecUp -- No --> HoldR
    CheckOverloadR -- No --> CheckAllLowR
    CheckAllLowR -- Yes --> IncrLowCount
    IncrLowCount --> CheckConsecDown
    CheckConsecDown -- Yes --> ScaleDownR
    CheckConsecDown -- No --> HoldR
    CheckAllLowR -- No --> HoldR

    StoreHist --> CheckFastPath
    CheckFastPath -- Yes (Accel detected) --> FastScaleUp
    CheckFastPath -- No --> CheckAnomaly
    CheckAnomaly -- Anomaly Detected --> LowerThresholds
    CheckAnomaly -- Normal Load --> StandardThresholds
    LowerThresholds & StandardThresholds --> RunForecast
    RunForecast --> CheckAnyForecast
    CheckAnyForecast -- Yes (Future Overload) --> PredictiveScaleUp
    CheckAnyForecast -- No --> CheckAllForecastLow
    CheckAllForecastLow -- Yes (Future Low Load) --> PredictiveScaleDown
    CheckAllForecastLow -- No --> PredictiveHold
```

### 5.1 Comparative Logic Breakdown

| Parameter / Behavior | Reactive Scheduler ([`reactive_scheduler.py`](file://<repo>/model/reactive_scheduler.py)) | Predictive Scheduler ([`predictive_scheduler.py`](file://<repo>/model/predictive_scheduler.py)) |
| :--- | :--- | :--- |
| **Monitored Variables** | Observed instantaneous utilization $(t)$ | Observed history $(t-19 \dots t)$ + Forecast horizon $(t+1 \dots t+5)$ |
| **Scale-Up Thresholds** | $\text{CPU} > 80\% \lor \text{Mem} > 80\% \lor \text{Net} > 85\%$ | $\text{CPU} > 65\% \lor \text{Mem} > 65\% \lor \text{Net} > 70\%$ (proactive) |
| **Anomaly Adaptation** | None (unaware of structural shift) | Temporarily attenuates thresholds by $10\%$ ($\text{CPU} \to 58.5\%$) |
| **Surge Fast-Path** | None (must wait for consecutive breaches) | Second-order acceleration check $\frac{d^2 \text{load}}{dt^2} > 0.15 \cdot \text{Cap}$ |
| **Scaling Cooldown** | Counter-based ($2$ steps up, $5$ steps down) | Cooldown state timer ($3$ steps between decisions) |
| **Scale-Down Policy** | All resources $< 40\%$ for $5$ consecutive steps | All resources $< 30\%$ across entire 5-step forecast |
| **Response Timing** | **Post-overload** (suffers provisioning lag) | **Pre-overload** (allocates ahead of load peak) |

---

## 6. Layer 3: Backend Orchestration & REST API (`backend/`)

Built on **Django 6** and **Django REST Framework (DRF) 3.17**, the backend acts as the orchestration middleware between persistence, client presentation, and the Python ML module. It implements a Clean Service Layer Pattern where views handle serialization and HTTP semantics while business logic resides in dedicated `services.py` modules.

### 6.1 Modular Django Application Structure

1. **`simulation/`** ([`views.py`](file://<repo>/backend/simulation/views.py), [`models.py`](file://<repo>/backend/simulation/models.py)):
   - Manages workload synthesis and trace imports.
   - Models: [`WorkloadRun`](file://<repo>/backend/simulation/models.py#L6-L23), [`WorkloadDataPoint`](file://<repo>/backend/simulation/models.py#L26-L38).
2. **`scheduler/`** ([`views.py`](file://<repo>/backend/scheduler/views.py), [`models.py`](file://<repo>/backend/scheduler/models.py)):
   - Executes individual and head-to-head simulations of reactive and predictive schedulers.
   - Models: [`SchedulerRun`](file://<repo>/backend/scheduler/models.py#L7-L38), [`SchedulerAction`](file://<repo>/backend/scheduler/models.py#L41-L57).
3. **`ml_model/`** ([`views.py`](file://<repo>/backend/ml_model/views.py), [`models.py`](file://<repo>/backend/ml_model/models.py)):
   - Controls asynchronous/synchronous training loops, model comparison, and statistical validations.
   - Models: [`ModelTrainingRun`](file://<repo>/backend/ml_model/models.py#L5-L32), [`ModelComparisonResult`](file://<repo>/backend/ml_model/models.py#L35-L67), [`StatisticalValidationRun`](file://<repo>/backend/ml_model/models.py#L69-L89).
4. **`metrics/`** ([`views.py`](file://<repo>/backend/metrics/views.py)):
   - Aggregates system-wide analytics, SLA violation percentages, and infrastructure costs.
5. **`evaluation/`** ([`views.py`](file://<repo>/backend/evaluation/views.py), [`models.py`](file://<repo>/backend/evaluation/models.py)):
   - Manages head-to-head evaluation benchmarks.
   - Model: [`EvaluationResult`](file://<repo>/backend/evaluation/models.py#L6-L39).
6. **`anomaly/`** ([`views.py`](file://<repo>/backend/anomaly/views.py), [`models.py`](file://<repo>/backend/anomaly/models.py)):
   - Stores telemetry detection traces from Z-Score and Isolation Forest flags.
   - Model: [`AnomalyLogEntry`](file://<repo>/backend/anomaly/models.py#L6-L23).

### 6.2 Primary REST Endpoints Catalog

| HTTP Method | Route | Description | Request Body / Parameters | Key Response Attributes |
| :--- | :--- | :--- | :--- | :--- |
| `POST` | `/api/simulation/generate/` | Generates or loads workload time-series | `{"pattern": "combined", "steps": 300, "seed": 42}` | `id, pattern, steps, datapoints: [...]` |
| `GET` | `/api/simulation/runs/` | Lists stored simulation runs | None | List of `WorkloadRun` summaries |
| `GET` | `/api/simulation/trace-preview/` | Previews a Bitbrains trace slice | Query: `?pattern=bitbrains_trace&steps=200` | Four-resource trace array |
| `POST` | `/api/scheduler/reactive/` | Runs baseline reactive scheduler | `{"pattern": "spike", "steps": 200, "seed": 42}` | `SchedulerRun` with action trace |
| `POST` | `/api/scheduler/predictive/` | Runs proactive predictive scheduler | `{"pattern": "spike", "steps": 200, "seed": 42}` | `SchedulerRun` with ML action trace |
| `POST` | `/api/scheduler/compare/` | Executes both schedulers synchronously | `{"pattern": "spike", "steps": 200, "seed": 42}` | `{"reactive": {...}, "predictive": {...}}` |
| `POST` | `/api/ml/train/` | Trains single or all models | `{"model_type": "all"}` | List of `ModelTrainingRun` records |
| `GET` | `/api/ml/status/` | Readiness and latest metrics of 4 models | None | `{"statuses": {...}, "lstm": {...}}` |
| `POST` | `/api/ml/compare-models/` | Live inference comparison across all 4 models | `{"pattern": "combined", "steps": 300, "seed": 42}` | `metrics: {gbr, lstm, arima, combined}, chart` |
| `POST` | `/api/ml/statistical-validation/` | Executes $N$-run Monte Carlo validation | `{"n_runs": 20, "pattern": "combined"}` | `lstm_win_rate, runs: [...], summary` |
| `GET` | `/api/metrics/summary/` | Aggregate platform KPIs across all runs | None | `avg_overload, total_cost, reactive_stats` |
| `GET` | `/api/anomaly/summary/` | Aggregate anomaly detection statistics | None | `total_anomalies, anomaly_rate, z_score_flags` |
| `GET` | `/api/anomaly/logs/` | Detailed per-step anomaly audit logs | None | List of `AnomalyLogEntry` |

### 6.3 Relational Database Schema (`db.sqlite3`)

```mermaid
erDiagram
    WorkloadRun ||--o{ WorkloadDataPoint : contains
    WorkloadRun ||--o{ SchedulerRun : evaluated_by
    SchedulerRun ||--o{ SchedulerAction : records
    SchedulerRun ||--o{ EvaluationResult : reactive_eval
    SchedulerRun ||--o{ EvaluationResult : predictive_eval

    WorkloadRun {
        int id PK
        string pattern
        int steps
        int seed
        datetime created_at
        string label
    }

    WorkloadDataPoint {
        int id PK
        int run_id FK
        int time_step
        float workload
        float memory_usage
        float network_io
    }

    SchedulerRun {
        int id PK
        int workload_run_id FK
        string scheduler_type
        string pattern
        int steps
        int seed
        int overload_events
        float overload_rate
        float avg_cpu
        float avg_memory
        float avg_network
        float avg_capacity
        float total_cost
        int scale_up_count
        int scale_down_count
        datetime created_at
    }

    SchedulerAction {
        int id PK
        int run_id FK
        int time_step
        float workload
        int capacity
        float cpu_usage
        float memory_usage
        float network_io
        boolean overloaded
        string action
        string trigger_resource
    }

    ModelTrainingRun {
        int id PK
        string model_type
        string status
        float rmse
        float mae
        float r2
        float accuracy
        json extra_info
        datetime started_at
        datetime finished_at
    }

    ModelComparisonResult {
        int id PK
        string pattern
        int series_length
        int seed
        float gbr_r2
        float lstm_r2
        float arima_r2
        float combined_r2
        string best_model
        datetime created_at
    }

    AnomalyLogEntry {
        int id PK
        int time_step
        float cpu_usage
        float memory_usage
        float network_io
        boolean is_anomaly
        boolean z_score_flag
        boolean iforest_flag
        string scheduler_type
        datetime created_at
    }

    EvaluationResult {
        int id PK
        string pattern
        int steps
        int seed
        float overload_reduction
        float cost_difference
        int reactive_run_id
        int predictive_run_id
        datetime created_at
    }
```

---

## 7. Layer 4: Presentation & Research Dashboard (`frontend/`)

Developed with **React 18** and bundled with **Vite**, the frontend implements a research-oriented dashboard configured with an academic monochrome aesthetic using *Inter* for prose and *JetBrains Mono* for telemetry and code.

### 7.1 Page Catalog & Information Architecture
Structured in [`Sidebar.jsx`](file://<repo>/frontend/src/components/Sidebar.jsx) and routed in [`App.jsx`](file://<repo>/frontend/src/App.jsx):

```
├── Research
│   └── Overview (DashboardPage.jsx)           → Executive summary, architecture highlights, system health
├── Experiment
│   ├── Workload Simulation (SimulationPage.jsx) → Synthetic multi-resource generator & interactive visualizer
│   ├── Real-World Dataset (RealWorldDatasetPage.jsx) → Bitbrains GWA-T-12 trace exploration
│   └── Model Training (TrainingPage.jsx)       → Trigger sequential/individual training & view loss metrics
└── Results
    ├── Findings (FindingsPage.jsx)             → Reactive vs Predictive scheduler comparison runs & cost curves
    ├── Models Comparison (ModelComparisonPage.jsx) → Live 4-model evaluation on identical synthetic/real data
    ├── Statistical Validation (StatisticalValidationPage.jsx) → 20-run Monte Carlo validation & win-rate violin/bar charts
    ├── Metrics (MetricsPage.jsx)               → Global platform KPIs, SLA violations, radar performance charts
    ├── Run Logs (LogsPage.jsx)                 → Historical database execution logs & action inspections
    └── Anomaly Log (AnomalyLogPage.jsx)         → Telemetry audit trail for Z-score and Isolation Forest triggers
```

### 7.2 Custom Charting Infrastructure (`frontend/src/charts/`)
Built with **Chart.js 4** and **react-chartjs-2**:
- **[`WorkloadChart.jsx`](file://<repo>/frontend/src/charts/WorkloadChart.jsx)**: Multi-axis timeseries rendering 4 resource signals (CPU, Memory, Network, Disk) simultaneously with live playback scrubbing.
- **[`ForecastChart.jsx`](file://<repo>/frontend/src/charts/ForecastChart.jsx)**: Overlays ground truth test series with forecasted 5-step projections across the 4 candidate models.
- **[`ComparisonChart.jsx`](file://<repo>/frontend/src/charts/ComparisonChart.jsx)**: Synchronized dual-pane view mapping workload demands against provisioned capacity steps for both Reactive and Predictive schedulers, shading overload intervals in red.
- **[`BarCompareChart.jsx`](file://<repo>/frontend/src/charts/BarCompareChart.jsx)**: Side-by-side grouped bar chart contrasting overload rates, provisioned capacities, and total monetary costs.
- **[`RadarChart.jsx`](file://<repo>/frontend/src/charts/RadarChart.jsx)**: Multi-axis radial chart evaluating R² goodness of fit, RMSE accuracy, MAE accuracy, and overall fit quality across GBR, LSTM, ARIMA, and Combined.

---

## 8. End-to-End Execution & Data Flow

The following sequence diagram captures the interaction lifecycle when a researcher initiates a comparative evaluation from the user interface:

```mermaid
sequenceDiagram
    autonumber
    actor Researcher as User / Browser
    participant FE as React Dashboard (FindingsPage)
    participant API as Django REST API (/api/scheduler/compare/)
    participant Svc as Scheduler Service
    participant WGen as Workload Generator
    participant RSched as ReactiveScheduler
    participant PSched as PredictiveScheduler
    participant Infer as Inference Gateway
    participant Anom as AnomalyDetector
    participant DB as SQLite (db.sqlite3)

    Researcher->>FE: Click "Run Comparison" (pattern="spike", steps=200)
    FE->>API: POST /api/scheduler/compare/
    API->>Svc: run_comparison("spike", 200, seed=42)
    Svc->>WGen: generate_multivariate("spike", 200, 42)
    WGen-->>Svc: returns workload_mv (200, 3)

    rect rgb(30, 30, 45)
        note right of Svc: Simulation Loop 1: Reactive Scheduler Baseline
        loop For t = 0 to 199
            Svc->>RSched: decide(current_load, cpu_pct, mem_pct, net_pct)
            RSched-->>Svc: capacity C_reactive (scaled AFTER overload)
        end
    end

    rect rgb(25, 40, 30)
        note right of Svc: Simulation Loop 2: Proactive Predictive Scheduler
        loop For t = 0 to 199
            Svc->>PSched: observe(load, cpu_pct, mem_pct, net_pct)
            PSched->>Anom: detect(latest_3d_obs)
            Anom-->>PSched: is_anomaly (bool)
            opt If anomaly detected
                PSched->>PSched: Lower scale-up thresholds by 10%
            end
            PSched->>Infer: predict("combined", window_20x3)
            Infer-->>PSched: forecast_5x3 (CPU, Mem, Net)
            PSched->>PSched: Check future thresholds & spike fast-path
            PSched-->>Svc: capacity C_predictive (scaled BEFORE overload)
        end
    end

    Svc->>DB: Save SchedulerRun & SchedulerAction (bulk_create)
    Svc->>DB: Save AnomalyLogEntry & EvaluationResult
    Svc-->>API: Return serialized comparison payload
    API-->>FE: HTTP 201 Created { reactive: {...}, predictive: {...} }
    FE->>Researcher: Render Dual Capacity Curves & Metric Deltas
```

---

## 9. Containerization & Deployment Architecture

The system is containerized via Docker and orchestrated with [`docker-compose.yml`](file://<repo>/docker-compose.yml) to ensure reproducible execution across heterogeneous operating environments:

```
docker-compose.yml
 ├── Service: trainer (Dockerfile.backend)
 │    ├── Command: python model/train_all.py
 │    ├── Mounts: model_artifacts (volume)
 │    └── Lifecycle: Initializes model pipeline, persists .pt/.pkl, and exits (code 0)
 │
 ├── Service: backend (Dockerfile.backend)
 │    ├── Depends On: trainer (condition: service_completed_successfully)
 │    ├── Port: 8000:8000
 │    ├── Volumes: model_artifacts (shared), db_data (SQLite persistence)
 │    └── Command: python manage.py migrate && runserver 0.0.0.0:8000
 │
 └── Service: frontend (Dockerfile.frontend)
      ├── Depends On: backend
      ├── Port: 3000:3000
      ├── Multi-Stage Build:
      │    Stage 1: node:20-slim → npm ci → vite build (outputs dist/)
      │    Stage 2: node:20-slim → npm install -g serve → serve -s dist -l 3000
      └── Environment: VITE_API_URL=http://localhost:8000/api
```

### Build and Operation Makefile Targets
The repository includes a top-level [`Makefile`](file://<repo>/Makefile) standardizing development lifecycles:
- `make install`: Sets up local Python virtual environment (`backend/requirements.txt`) and Node dependencies (`npm install`).
- `make train`: Executes sequential ML model training via [`train_all.py`](file://<repo>/model/train_all.py).
- `make migrate`: Applies Django ORM schema migrations.
- `make run-backend`: Launches Django REST framework development server on port 8000.
- `make run-frontend`: Boots Vite development server on port 5173.
- `make evaluate`: Runs headless CLI benchmark evaluating schedulers across all 4 synthetic patterns.
- `make docker-up`: Builds and orchestrates trainer, backend, and frontend containers in dependency order.

---

## 10. File & Code Symbol Reference Index

### 10.1 Machine Learning Module (`model/`)

| File | Primary Classes & Code Symbols | Functional Role |
| :--- | :--- | :--- |
| [`workload_generator.py`](file://<repo>/model/workload_generator.py) | [`generate_from_real_data`](file://<repo>/model/workload_generator.py)<br/>[`generate_multivariate`](file://<repo>/model/workload_generator.py)<br/>[`to_dataframe`](file://<repo>/model/workload_generator.py) | Loads Bitbrains slices as four normalized resources. |
| [`train_gbr.py`](file://<repo>/model/train_gbr.py) | [`build_dataset`](file://<repo>/model/train_gbr.py#L43-L68)<br/>[`train`](file://<repo>/model/train_gbr.py#L71-L197) | Builds multi-output GBR regression model mapping 60 input features to 15 predicted outputs. |
| [`lstm_model.py`](file://<repo>/model/lstm_model.py) | [`LSTMForecaster`](file://<repo>/model/lstm_model.py#L48-L343)<br/>[`LSTMForecaster._build_model`](file://<repo>/model/lstm_model.py#L69-L105)<br/>[`LSTMForecaster.fit`](file://<repo>/model/lstm_model.py#L129-L260)<br/>[`LSTMForecaster.predict`](file://<repo>/model/lstm_model.py#L262-L290)<br/>[`get_lstm`](file://<repo>/model/lstm_model.py#L346-L352) | PyTorch bi-layer LSTM forecaster with Batch Normalization, Dropout, and Cosine Annealing. |
| [`arima_model.py`](file://<repo>/model/arima_model.py) | [`ARIMAForecaster`](file://<repo>/model/arima_model.py#L44-L242)<br/>[`ARIMAForecaster.fit`](file://<repo>/model/arima_model.py#L62-L170)<br/>[`ARIMAForecaster.predict`](file://<repo>/model/arima_model.py#L172-L208)<br/>[`get_arima`](file://<repo>/model/arima_model.py#L245-L251) | Multi-resource ARIMA forecaster employing exhaustive AIC grid search per resource channel. |
| [`combined_model.py`](file://<repo>/model/combined_model.py) | [`CombinedForecaster`](file://<repo>/model/combined_model.py#L29-L277)<br/>[`CombinedForecaster.fit`](file://<repo>/model/combined_model.py#L45-L188)<br/>[`CombinedForecaster.predict`](file://<repo>/model/combined_model.py#L190-L244)<br/>[`get_combined`](file://<repo>/model/combined_model.py#L280-L286) | Adaptive ensemble dynamically weighting LSTM and ARIMA predictions using inverse-RMSE. |
| [`anomaly_detector.py`](file://<repo>/model/anomaly_detector.py) | [`AnomalyDetector`](file://<repo>/model/anomaly_detector.py#L27-L187)<br/>[`AnomalyDetector.fit`](file://<repo>/model/anomaly_detector.py#L50-L94)<br/>[`AnomalyDetector.detect`](file://<repo>/model/anomaly_detector.py#L96-L130)<br/>[`AnomalyDetector.detect_batch`](file://<repo>/model/anomaly_detector.py#L132-L149) | Dual-strategy anomaly detector combining Rolling Z-Score ($3.0\sigma$) and Isolation Forest ($0.05$). |
| [`reactive_scheduler.py`](file://<repo>/model/reactive_scheduler.py) | [`ReactiveScheduler`](file://<repo>/model/reactive_scheduler.py#L20-L143)<br/>[`ReactiveScheduler.decide`](file://<repo>/model/reactive_scheduler.py#L65-L132)<br/>[`ReactiveScheduler.reset`](file://<repo>/model/reactive_scheduler.py#L138-L143) | Multi-resource threshold reactive scheduler scaling only after overload is observed. |
| [`predictive_scheduler.py`](file://<repo>/model/predictive_scheduler.py) | [`PredictiveScheduler`](file://<repo>/model/predictive_scheduler.py#L27-L236)<br/>[`PredictiveScheduler.observe`](file://<repo>/model/predictive_scheduler.py#L101-L121)<br/>[`PredictiveScheduler.decide`](file://<repo>/model/predictive_scheduler.py#L123-L225)<br/>[`PredictiveScheduler.reset`](file://<repo>/model/predictive_scheduler.py#L231-L236) | ML-driven proactive scheduler with anomaly margin attenuation and acceleration fast-path. |
| [`inference.py`](file://<repo>/model/inference.py) | [`predict`](file://<repo>/model/inference.py#L72-L131)<br/>[`predict_all`](file://<repo>/model/inference.py#L134-L142)<br/>[`model_is_ready`](file://<repo>/model/inference.py#L145-L157)<br/>[`invalidate_cache`](file://<repo>/model/inference.py#L160-L170) | Unified prediction facade providing singleton model caching and format normalization. |
| [`train_all.py`](file://<repo>/model/train_all.py) | [`train_all`](file://<repo>/model/train_all.py#L30-L196) | Master pipeline orchestrating sequential training of GBR, LSTM, ARIMA, Combined, and AnomalyDetector. |
| [`evaluate.py`](file://<repo>/model/evaluate.py) | [`run_simulation`](file://<repo>/model/evaluate.py#L25-L72)<br/>[`compare_schedulers`](file://<repo>/model/evaluate.py#L75-L112) | Standalone simulation driver comparing reactive and predictive schedulers across all patterns. |
| [`metrics_collector.py`](file://<repo>/model/metrics_collector.py) | [`StepRecord`](file://<repo>/model/metrics_collector.py#L22-L38)<br/>[`MetricsCollector`](file://<repo>/model/metrics_collector.py#L41-L136)<br/>[`CAPACITY_PER_UNIT`](file://<repo>/model/metrics_collector.py#L19) | Per-step simulation telemetry recorder computing SLA violations, average load, and costs. |

### 10.2 Data Loader (`data/`)

| File | Primary Functions & Code Symbols | Functional Role |
| :--- | :--- | :--- |
| [`bitbrains_loader.py`](file://<repo>/data/bitbrains_loader.py) | [`load`](file://<repo>/data/bitbrains_loader.py#L133-L151)<br/>[`download_and_process`](file://<repo>/data/bitbrains_loader.py#L57-L130)<br/>[`_to_standard_resources`](file://<repo>/data/bitbrains_loader.py#L45-L54) | Loads and normalizes the Bitbrains GWA-T-12 trace into CPU, memory, network, and disk channels. |

### 10.3 Backend Django Applications (`backend/`)

| File | Primary Classes & Code Symbols | Functional Role |
| :--- | :--- | :--- |
| [`backend/config/urls.py`](file://<repo>/backend/config/urls.py) | `urlpatterns` | Root URL router dispatching to the 6 internal service apps. |
| [`simulation/models.py`](file://<repo>/backend/simulation/models.py) | [`WorkloadRun`](file://<repo>/backend/simulation/models.py#L6-L23)<br/>[`WorkloadDataPoint`](file://<repo>/backend/simulation/models.py#L26-L38) | ORM models storing generated workload metadata and per-step telemetry signals. |
| [`simulation/views.py`](file://<repo>/backend/simulation/views.py) | [`GenerateWorkloadView`](file://<repo>/backend/simulation/views.py#L14)<br/>[`WorkloadRunListView`](file://<repo>/backend/simulation/views.py#L28)<br/>[`TracePreviewView`](file://<repo>/backend/simulation/views.py#L38) | API controllers for workload synthesis, history retrieval, and trace previewing. |
| [`scheduler/models.py`](file://<repo>/backend/scheduler/models.py) | [`SchedulerRun`](file://<repo>/backend/scheduler/models.py#L7-L38)<br/>[`SchedulerAction`](file://<repo>/backend/scheduler/models.py#L41-L57) | ORM models tracking simulation execution KPIs and discrete allocation steps. |
| [`scheduler/views.py`](file://<repo>/backend/scheduler/views.py) | [`RunReactiveView`](file://<repo>/backend/scheduler/views.py#L17-L29)<br/>[`RunPredictiveView`](file://<repo>/backend/scheduler/views.py#L31-L43)<br/>[`RunComparisonView`](file://<repo>/backend/scheduler/views.py#L45-L63) | API endpoints executing reactive, predictive, and head-to-head scheduler runs. |
| [`ml_model/models.py`](file://<repo>/backend/ml_model/models.py) | [`ModelTrainingRun`](file://<repo>/backend/ml_model/models.py#L5-L32)<br/>[`ModelComparisonResult`](file://<repo>/backend/ml_model/models.py#L35-L67)<br/>[`StatisticalValidationRun`](file://<repo>/backend/ml_model/models.py#L69-L89) | Stores training histories, side-by-side R² comparison runs, and Monte Carlo records. |
| [`ml_model/views.py`](file://<repo>/backend/ml_model/views.py) | [`TrainView`](file://<repo>/backend/ml_model/views.py#L14-L32)<br/>[`ModelStatusView`](file://<repo>/backend/ml_model/views.py#L34-L38)<br/>[`ModelCompareView`](file://<repo>/backend/ml_model/views.py#L71-L86)<br/>[`StatisticalValidationView`](file://<repo>/backend/ml_model/views.py#L88-L140) | REST controllers managing training triggers, model readiness, and statistical runs. |
| [`metrics/views.py`](file://<repo>/backend/metrics/views.py) | [`MetricListView`](file://<repo>/backend/metrics/views.py#L10-L22)<br/>[`MetricSummaryView`](file://<repo>/backend/metrics/views.py#L25-L71) | Aggregation controller computing aggregate overload rates, average capacity, and costs. |
| [`evaluation/models.py`](file://<repo>/backend/evaluation/models.py) | [`EvaluationResult`](file://<repo>/backend/evaluation/models.py#L6-L39) | Stores benchmark results comparing reactive vs predictive overload reduction percentages. |
| [`anomaly/models.py`](file://<repo>/backend/anomaly/models.py) | [`AnomalyLogEntry`](file://<repo>/backend/anomaly/models.py#L6-L23) | Audit model logging Z-Score and Isolation Forest flags alongside 3D telemetry. |

### 10.4 Frontend Dashboard (`frontend/src/`)

| File | Primary Component | Functional Role |
| :--- | :--- | :--- |
| [`App.jsx`](file://<repo>/frontend/src/App.jsx) | `App` | Root component configuring React Router dom routes and global toast notifications. |
| [`Sidebar.jsx`](file://<repo>/frontend/src/components/Sidebar.jsx) | `Sidebar` | Navigation bar grouping Research, Experiment, and Results sections with backend pulse indicator. |
| [`api.js`](file://<repo>/frontend/src/services/api.js) | `simulationAPI`, `schedulerAPI`, `mlAPI`, `metricsAPI`, `evaluationAPI`, `anomalyAPI` | Centralized Axios HTTP client layer communicating with the Django REST API. |
| [`DashboardPage.jsx`](file://<repo>/frontend/src/pages/DashboardPage.jsx) | `DashboardPage` | Research overview presenting problem statement, system pipeline, and high-level KPIs. |
| [`SimulationPage.jsx`](file://<repo>/frontend/src/pages/SimulationPage.jsx) | `SimulationPage` | Interactive simulation workspace generating and inspecting synthetic multi-resource signals. |
| [`RealWorldDatasetPage.jsx`](file://<repo>/frontend/src/pages/RealWorldDatasetPage.jsx) | `RealWorldDatasetPage` | Production dataset interface previewing Bitbrains GWA-T-12 trace slices. |
| [`TrainingPage.jsx`](file://<repo>/frontend/src/pages/TrainingPage.jsx) | `TrainingPage` | Model training hub reporting training progress, loss convergence, and artifact statuses. |
| [`FindingsPage.jsx`](file://<repo>/frontend/src/pages/FindingsPage.jsx) | `FindingsPage` | Comparative findings page executing live head-to-head reactive vs predictive scheduler runs. |
| [`ModelComparisonPage.jsx`](file://<repo>/frontend/src/pages/ModelComparisonPage.jsx) | `ModelComparisonPage` | Evaluates all 4 ML models on the identical live test window and displays forecast accuracy. |
| [`StatisticalValidationPage.jsx`](file://<repo>/frontend/src/pages/StatisticalValidationPage.jsx) | `StatisticalValidationPage` | N-run Monte Carlo validator executing 20 diverse seed runs to establish statistical significance. |
| [`MetricsPage.jsx`](file://<repo>/frontend/src/pages/MetricsPage.jsx) | `MetricsPage` | System performance KPIs, radar charts, and aggregate SLA penalty computations. |
| [`LogsPage.jsx`](file://<repo>/frontend/src/pages/LogsPage.jsx) | `LogsPage` | Telemetry logs viewer inspecting granular per-step capacity and resource states. |
| [`AnomalyLogPage.jsx`](file://<repo>/frontend/src/pages/AnomalyLogPage.jsx) | `AnomalyLogPage` | Dedicated anomaly log auditor detailing Z-Score and Isolation Forest trigger events. |
| [`WorkloadChart.jsx`](file://<repo>/frontend/src/charts/WorkloadChart.jsx) | `WorkloadChart` | Chart.js 3-channel line chart mapping CPU, memory, and network throughput signals. |
| [`ForecastChart.jsx`](file://<repo>/frontend/src/charts/ForecastChart.jsx) | `ForecastChart` | Multi-line Chart.js visualizer comparing actual workload against GBR, LSTM, ARIMA, and Combined. |
| [`ComparisonChart.jsx`](file://<repo>/frontend/src/charts/ComparisonChart.jsx) | `ComparisonChart` | Dual-canvas visualization plotting workload demand against capacity step curves with overload shading. |
| [`BarCompareChart.jsx`](file://<repo>/frontend/src/charts/BarCompareChart.jsx) | `BarCompareChart` | Grouped bar chart comparing overload percentages, capacity averages, and infrastructure costs. |
| [`RadarChart.jsx`](file://<repo>/frontend/src/charts/RadarChart.jsx) | `ModelRadarChart` | Radial radar chart comparing model accuracy, R² scores, and error metrics across models. |
