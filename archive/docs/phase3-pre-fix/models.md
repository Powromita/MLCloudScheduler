# Machine Learning Models Documentation

Comprehensive technical documentation for all Machine Learning forecasting
models and the anomaly detection subsystem in the **Adaptive Cloud Resource
Scheduler (Phase 3)**.

---

## Table of Contents
1. [Overview & Problem Formulation](#1-overview--problem-formulation)
2. [End-to-End Pipeline Architecture](#2-end-to-end-pipeline-architecture)
3. [Gradient Boosting Regressor (GBR)](#3-gradient-boosting-regressor-gbr)
4. [Long Short-Term Memory (LSTM)](#4-long-short-term-memory-lstm)
5. [AutoRegressive Integrated Moving Average (ARIMA)](#5-autoregressive-integrated-moving-average-arima)
6. [Combined Ensemble (LSTM + ARIMA)](#6-combined-ensemble-lstm--arima)
7. [Anomaly Detector](#7-anomaly-detector)
8. [Unified Inference Module](#8-unified-inference-module)
9. [Evaluation Metrics & Model Comparison](#9-evaluation-metrics--model-comparison)
10. [Artifact Summary & Persistence](#10-artifact-summary--persistence)

The repeatable Phase 3 evaluator is documented in
[PHASE_3_EVALUATION.md](PHASE_3_EVALUATION.md). It compares persistence and
moving-average baselines with GBR, LSTM, ARIMA, and Combined forecasts using
MAE, RMSE, R², and P95 absolute error per resource and horizon.

---

## 1. Overview & Problem Formulation

The scheduler operates on Bitbrains cloud telemetry across **four concurrent resource signals**:
1. **CPU Utilisation** ($u_{\text{cpu}} \in [0, 100]\%$): Primary compute workload signal.
2. **Memory Consumption** ($u_{\text{mem}} \in [0, 100]\%$): Inertial signal tracking allocations, lagging CPU compute activity.
3. **Network I/O Throughput** ($u_{\text{net}} \in [0, 100]\%$): Bursty transport signal driven by requests and stochastic traffic packet bursts.
4. **Disk I/O Throughput** ($u_{\text{disk}} \in [0, 100]\%$): Read and write activity normalized to the scheduling range.

### Mathematical Formulation
Given an observed rolling history window of length $W = 20$ time steps across $K = 4$ resource dimensions:

$$\mathbf{X}_t = \begin{bmatrix}
u_{\text{cpu}}(t-W+1) & u_{\text{mem}}(t-W+1) & u_{\text{net}}(t-W+1) \\
\vdots & \vdots & \vdots \\
u_{\text{cpu}}(t) & u_{\text{mem}}(t) & u_{\text{net}}(t)
\end{bmatrix} \in \mathbb{R}^{20 \times 3}$$

The objective of each forecasting model is to predict the future workload vector across all four channels over a forecast horizon of $H = 5$ future time steps:

$$\mathbf{\hat{Y}}_{t+1:t+H} = \begin{bmatrix}
\hat{u}_{\text{cpu}}(t+1) & \hat{u}_{\text{mem}}(t+1) & \hat{u}_{\text{net}}(t+1) \\
\vdots & \vdots & \vdots \\
\hat{u}_{\text{cpu}}(t+H) & \hat{u}_{\text{mem}}(t+H) & \hat{u}_{\text{net}}(t+H)
\end{bmatrix} \in \mathbb{R}^{5 \times 3}$$

### Synthetic Resource Signal Correlation Model
In synthetic simulations implemented in [`model/workload_generator.py`](file://<repo>/model/workload_generator.py), the non-CPU channels are generated with realistic physical dynamics:
- **Memory Derivation**: [`derive_memory_usage()`](file://<repo>/model/workload_generator.py#L144-L159) models allocation latency with a 3-step lag and correlation $\rho \approx 0.75$:

  $$u_{\text{mem}}(t) = \text{clip}\left(0.7 \cdot u_{\text{cpu}}(t-3) + 0.3 \cdot u_{\text{cpu}}(t) + \mathcal{N}(0, 5^2), 0, 100\right)$$

- **Network I/O Derivation**: [`derive_network_io()`](file://<repo>/model/workload_generator.py#L162-L179) models proportional traffic with stochastic Poisson bursts:

  $$u_{\text{net}}(t) = \text{clip}\left(0.9 \cdot u_{\text{cpu}}(t) + S(t) + \mathcal{N}(0, 8^2), 0, 100\right)$$

  $$\text{where } S(t) = K \cdot U, \quad K \sim \text{Poisson}(\lambda=0.05), \quad U \sim \text{Uniform}(15, 40)$$

---

## 2. End-to-End Pipeline Architecture

The following diagram illustrates the interaction between training scripts, model artifacts, the unified inference layer, anomaly detection, and the predictive scheduler:

```mermaid
flowchart TD
    subgraph Data Generation & Ingestion
        WG["Workload Generator / Real Traces<br/>(model/workload_generator.py)"]
        CORPUS["Multi-Resource Time Series<br/>[CPU, Mem, Net]"]
        WG --> CORPUS
    end

    subgraph Offline Model Training
        CORPUS --> T_GBR["train_gbr.py"]
        CORPUS --> T_LSTM["train_lstm.py / lstm_model.py"]
        CORPUS --> T_ARIMA["train_arima.py / arima_model.py"]
        CORPUS --> T_ANOMALY["anomaly_detector.py"]

        T_GBR --> ART_GBR["gbr_model.pkl<br/>scaler.pkl<br/>gbr_meta.json"]
        T_LSTM --> ART_LSTM["lstm_model.pt<br/>lstm_scaler.pkl<br/>lstm_meta.json"]
        T_ARIMA --> ART_ARIMA["arima_meta.json<br/>arima_history.pkl"]

        ART_LSTM --> T_COMBINED["combined_model.py<br/>(Inverse-RMSE Weighting)"]
        ART_ARIMA --> T_COMBINED
        T_COMBINED --> ART_COMBINED["combined_meta.json"]
        T_ANOMALY --> ART_ANOMALY["anomaly_iforest.pkl<br/>anomaly_meta.json"]
    end

    subgraph Real-Time Online Scheduling
        TELEMETRY["Rolling Telemetry Window<br/>X ∈ ℝ^(20 × 3)"]
        INF["Unified Inference Interface<br/>(model/inference.py)"]
        ANOM["Anomaly Detector<br/>(Z-Score + Isolation Forest)"]
        SCHED["Predictive Scheduler<br/>(model/predictive_scheduler.py)"]

        TELEMETRY --> INF
        TELEMETRY --> ANOM

        ART_COMBINED -.-> INF
        ART_ANOMALY -.-> ANOM

        INF -->|"5-step forecast Ŷ ∈ ℝ^(5 × 3)"| SCHED
        ANOM -->|"Anomaly Flag (Lower thresholds 10%)"| SCHED
        SCHED -->|"Allocation Decision (C ∈ [1, 20])"| VM_ACTUATOR["Cloud Cluster Actuator"]
    end
```

---

## 3. Gradient Boosting Regressor (GBR)

- **Source File**: [`model/train_gbr.py`](file://<repo>/model/train_gbr.py)
- **Primary Function**: [`train()`](file://<repo>/model/train_gbr.py#L71-L192)
- **Dataset Builder**: [`build_dataset()`](file://<repo>/model/train_gbr.py#L43-L68)

### Architectural Specifications
GBR serves as the strong classical tabular baseline. Because standard gradient boosting trees predict scalar targets, multi-horizon and multi-resource forecasting is achieved by wrapping individual decision tree ensembles in scikit-learn's [`MultiOutputRegressor`](file://<repo>/model/train_gbr.py#L27).

- **Base Estimator**: [`GradientBoostingRegressor`](file://<repo>/model/train_gbr.py#L26)
  - `n_estimators = 200`: Number of boosting iterations / decision trees per output dimension.
  - `max_depth = 5`: Maximum depth of individual regression trees to constrain overfitting.
  - `learning_rate = 0.05`: Step size shrinkage applied to tree updates.
  - `subsample = 0.8`: Stochastic gradient boosting subsampling ratio (80% per tree).
  - `random_state = 42`: Deterministic pseudo-random seed.
  - `n_jobs = -1`: Fully parallelized tree training across all CPU cores.
- **Ensemble Wrapper**: 15 distinct regression models trained simultaneously (one model for each of the $5 \times 3 = 15$ target coordinates).

### Input & Output Dimensionality
- **Input Representation**: Flattened rolling window vector:
  $$\mathbf{x}_{\text{flat}} = \text{vec}(\mathbf{X}_t) \in \mathbb{R}^{60} \quad (20 \text{ steps} \times 3 \text{ resource channels})$$
- **Output Representation**: Flattened prediction vector reshaped back into matrix form:
  $$\mathbf{\hat{y}}_{\text{flat}} \in \mathbb{R}^{15} \longrightarrow \mathbf{\hat{Y}} \in \mathbb{R}^{5 \times 3}$$

### Feature Normalization & Preprocessing
GBR applies [`MinMaxScaler`](file://<repo>/model/train_gbr.py#L28) fitted on the 3 raw features across the training set:

$$x'_{i, k} = \frac{x_{i, k} - \min(x_{*, k})}{\max(x_{*, k}) - \min(x_{*, k})}, \quad k \in \{\text{cpu}, \text{mem}, \text{net}\}$$

The scaler parameters are persisted in `model/saved_models/scaler.pkl` and reused at test time and inference.

### Training Corpus
Training data is generated by concatenating 7 diverse workload patterns totaling **~3,300 time steps**:
1. Gradual growth: 500 steps, seed 1
2. Spike surges: 500 steps, seed 2
3. Periodic oscillations: 500 steps, seed 3
4. Combined complex pattern: 600 steps, seed 4
5. Secondary gradual pattern: 400 steps, seed 5
6. Secondary spike pattern: 400 steps, seed 6
7. Secondary periodic pattern: 400 steps, seed 7

The sliding-window transformation yields samples split with `train_test_split(test_size=0.2, random_state=42)`.

### Persisted Artifacts
- `model/saved_models/gbr_model.pkl`: Serialized `MultiOutputRegressor` object containing 15 boosting trees.
- `model/saved_models/scaler.pkl`: Serialized `MinMaxScaler` fitted on 4 resource columns.
- `model/saved_models/gbr_meta.json`:
  ```json
  {
    "n_features": 3,
    "window_size": 20,
    "forecast_horizon": 5
  }
  ```

---

## 4. Deep Hybrid Forecaster (CNN + BiLSTM + Temporal Attention)

- **Source Files**: [`model/lstm_model.py`](file://<repo>/model/lstm_model.py), [`model/train_lstm.py`](file://<repo>/model/train_lstm.py)
- **Primary Classes**: [`LSTMForecaster`](file://<repo>/model/lstm_model.py#L181-L536), [`TemporalAttention`](file://<repo>/model/lstm_model.py#L125-L149), [`_Net`](file://<repo>/model/lstm_model.py#L151-L180)
- **Feature Engineering**: [`engineer_features()`](file://<repo>/model/lstm_model.py#L66-L122)
- **Helper / Singleton**: [`get_lstm()`](file://<repo>/model/lstm_model.py#L540-L549)

### Feature Engineering Pipeline
Before feeding sequences into the neural network, raw multivariate telemetry (CPU, Memory, Network) undergoes domain-specific feature expansion via `engineer_features(data, n_lag=5, roll_win=5)`:
1. **Variance Stabilization**: $\log(1 + x)$ transformation across all resource channels to compress high-variance spikes.
2. **Autoregressive Lag Features**: 5 historical lag steps ($t-1, \dots, t-5$) per resource channel to provide immediate temporal context.
3. **Rolling Window Statistics**: 5-step rolling mean $\mu_5$ (trend indicator) and rolling standard deviation $\sigma_5$ (burstiness/volatility indicator) per resource.
4. **Feature Expansion**: Expands $K = 3$ raw input signals into $3 \times (1 + 5 + 2) = \mathbf{24}$ engineered feature channels.

### Neural Network Architecture
The network combines 1D temporal convolutions, stacked bidirectional LSTMs, and additive temporal self-attention:

```
Input Sequence: (Batch_Size, Window=40, Features=24)
     │
     ▼
┌────────────────────────────────────────────────────────┐
│  Conv1D (in=24, out=64, kernel=3, padding=1) + ReLU    │
│  MaxPool1D (kernel_size=2)                             │
└────────────────────────────────────────────────────────┘
     │   Sequence downsampled to length 20, 64 feature maps
     ▼
┌────────────────────────────────────────────────────────┐
│  BiLSTM Layer 1 (hidden=64, bidirectional=True)        │
│  Dropout (p=0.20)                                      │
└────────────────────────────────────────────────────────┘
     │   Hidden state dim: 64 × 2 = 128
     ▼
┌────────────────────────────────────────────────────────┐
│  BiLSTM Layer 2 (hidden=32, bidirectional=True)        │
└────────────────────────────────────────────────────────┘
     │   Hidden state dim: 32 × 2 = 64
     ▼
┌────────────────────────────────────────────────────────┐
│  Temporal Attention (Bahdanau Additive Attention)       │
│  e_t = v^T tanh(W_h h_t + b),  α_t = softmax(e_t)      │
│  Context Vector c = Σ α_t h_t -> (Batch_Size, 64)      │
└────────────────────────────────────────────────────────┘
     │
     ▼
┌────────────────────────────────────────────────────────┐
│  Dense Head (Linear: 64 -> 32, ReLU)                   │
│  Output Projection (Linear: 32 -> Horizon × Features)  │
│  32 -> 5 × 3 = 15 values                               │
└────────────────────────────────────────────────────────┘
     │
     ▼
Reshape -> (Batch_Size, 5, 4)
```

#### Temporal Attention Mechanism
For each hidden state $\mathbf{h}_t \in \mathbb{R}^{d}$ ($t \in [1, T]$) produced by the second BiLSTM layer:

$$e_t = \mathbf{v}^\top \tanh(\mathbf{W} \mathbf{h}_t + \mathbf{b})$$

$$\alpha_t = \frac{\exp(e_t)}{\sum_{j=1}^T \exp(e_j)}$$

$$\mathbf{c} = \sum_{t=1}^T \alpha_t \mathbf{h}_t \in \mathbb{R}^{64}$$

The context vector $\mathbf{c}$ focuses capacity on critical burst intervals rather than uniformly averaging time steps.

### Training & Optimization Strategy
- **Loss Function**: Smooth L1 / Huber Loss ($\delta = 1.0$) for robust gradient updates against stochastic trace spikes:
  $$\mathcal{L}_{\text{Huber}}(y, \hat{y}) = \begin{cases} \frac{1}{2}(y - \hat{y})^2 & \text{for } |y - \hat{y}| \le \delta \\ \delta(|y - \hat{y}| - \frac{1}{2}\delta) & \text{otherwise} \end{cases}$$
- **Optimizer**: Adam ($\text{lr} = 10^{-3}$, $\beta_1 = 0.9$, $\beta_2 = 0.999$, $\text{weight\_decay} = 10^{-5}$).
- **Batch Size**: 64 samples per mini-batch.
- **Learning Rate Schedule**: `CosineAnnealingWarmRestarts` with initial restart period $T_0 = 30$, $T_{\text{mult}} = 2$.
- **Gradient Clipping**: `clip_grad_norm_(max_norm=1.0)`.
- **Early Stopping**: Strict patience of 30 epochs restoring the best checkpoint.
- **Maximum Epochs**: 150 epochs.

### Dual-Scaler Normalization
To prevent feature engineering artifacts from distorting predictions:
- `StandardScaler` (`lstm_scaler.pkl`): Fitted on the 24 engineered features to ensure zero-mean, unit-variance input tensors for the convolutional and recurrent layers.
- `MinMaxScaler` (`lstm_target_scaler.pkl`): Fitted purely on the 3 raw target columns ($[0, 100]\%$) for exact, leak-free inverse transformations back to physical resource percentages.

### Persisted Artifacts
- `model/saved_models/lstm_model.pt`: PyTorch weights checkpoint.
- `model/saved_models/lstm_scaler.pkl`: StandardScaler fitted on 24 engineered features.
- `model/saved_models/lstm_target_scaler.pkl`: MinMaxScaler fitted on 3 target channels.
- `model/saved_models/lstm_meta.json`:
  ```json
  {
    "architecture": "CNN+BiLSTM+Attention",
    "hidden_size": 64,
    "window_size": 40,
    "n_features": 3,
    "forecast_horizon": 5,
    "n_lag": 5,
    "roll_win": 5,
    "n_eng_features": 24,
    "loss": "HuberLoss"
  }
  ```

---

## 5. AutoRegressive Integrated Moving Average (ARIMA)

- **Source Files**: [`model/arima_model.py`](file://<repo>/model/arima_model.py), [`model/train_arima.py`](file://<repo>/model/train_arima.py)
- **Primary Class**: [`ARIMAForecaster`](file://<repo>/model/arima_model.py#L44-L240)
- **Safe Estimator**: [`_fit_arima_safe()`](file://<repo>/model/arima_model.py#L34-L42)
- **Singleton**: [`get_arima()`](file://<repo>/model/arima_model.py#L245-L250)

### Mathematical Formulation
For each resource channel $k \in \{\text{cpu}, \text{mem}, \text{net}\}$, an independent univariate $\text{ARIMA}(p, d, q)$ process is fitted on the stationarized difference series:

$$\left(1 - \sum_{i=1}^p \phi_i B^i\right) (1 - B)^d y_t = c + \left(1 + \sum_{j=1}^q \theta_j B^j\right) \varepsilon_t$$

Where:
- $B$ is the backshift lag operator ($B^k y_t = y_{t-k}$).
- $d \in \{0, 1\}$ is the integration order enforcing stationarity via differencing:
  $$\Delta^1 y_t = y_t - y_{t-1} = (1 - B) y_t$$
- $p \in \{0, 1, 2, 3\}$ is the autoregressive (AR) lag order.
- $q \in \{0, 1, 2, 3\}$ is the moving average (MA) error shock order.
- $\varepsilon_t \sim \text{WN}(0, \sigma^2)$ is white noise.

### Automatic Order Selection via AIC Grid Search
Rather than enforcing equal parameters across channels, independent grid optimization is performed:
- **Search Space**:
  $$p \in \{0, 1, 2, 3\}, \quad d \in \{0, 1\}, \quad q \in \{0, 1, 2, 3\}$$
  This evaluates $4 \times 2 \times 4 = 32$ candidate tuples per channel (128 fits across all 4 resources).
- **Optimization Criterion**: Minimization of Akaike's Information Criterion:
  $$\text{AIC} = 2k - 2\ln(\hat{L})$$
  where $k = p + q + 1$ is the number of estimated parameters and $\hat{L}$ is the maximized Gaussian likelihood.
- **Robust Fitting Wrapper**: [`_fit_arima_safe()`](file://<repo>/model/arima_model.py#L34-L42) catches and suppresses `ConvergenceWarning`, numerical instability, and non-invertible polynomial errors, assigning infinite AIC to non-convergent configurations.

### Walk-Forward Validation
Validation is executed on a held-out test split capped at 300 steps:
1. Model is initialized with training history.
2. At each test step $t$, a 1-step forecast $\hat{y}_t$ is calculated.
3. The true observation $y_t$ is appended to the rolling history list for subsequent forecasts.
4. If solver re-fitting encounters a numerical edge case, it falls back to persistence $\hat{y}_t = y_{t-1}$.

### Persisted Artifacts
- `model/saved_models/arima_meta.json`: Records per-channel selected orders and feature count:
  ```json
  {
    "model_type": "ARIMA",
    "orders": [
      [2, 1, 3],
      [2, 1, 2],
      [0, 1, 1]
    ],
    "n_features": 3
  }
  ```
- `model/saved_models/arima_history.pkl`: Recent observations preserved to supply warm history context for out-of-sample multi-step forecasts.

---

## 6. Combined Ensemble (LSTM + ARIMA)

- **Source File**: [`model/combined_model.py`](file://<repo>/model/combined_model.py)
- **Primary Class**: [`CombinedForecaster`](file://<repo>/model/combined_model.py#L29-L276)
- **Singleton**: [`get_combined()`](file://<repo>/model/combined_model.py#L280-L285)

### Per-Resource Adaptive Weighting Scheme
The ensemble combines the distinct strengths of deep recurrent representation (capturing sudden nonlinear surges) and autoregressive statistical filtering (capturing linear trend continuation). Instead of static uniform averaging, weights are allocated adaptively per resource based on individual validation error:

For each resource channel $r \in \{\text{cpu}, \text{memory}, \text{network}\}$:

$$w_{\text{lstm}, r} = \frac{\frac{1}{\text{RMSE}_{\text{lstm}, r} + \epsilon}}{\frac{1}{\text{RMSE}_{\text{lstm}, r} + \epsilon} + \frac{1}{\text{RMSE}_{\text{arima}, r} + \epsilon}}$$

$$w_{\text{arima}, r} = 1 - w_{\text{lstm}, r} = \frac{\frac{1}{\text{RMSE}_{\text{arima}, r} + \epsilon}}{\frac{1}{\text{RMSE}_{\text{lstm}, r} + \epsilon} + \frac{1}{\text{RMSE}_{\text{arima}, r} + \epsilon}}$$

where $\epsilon = 10^{-6}$ prevents zero-division.

The multi-step composite forecast for any future horizon step $h \in \{1, \dots, 5\}$ is:

$$\hat{y}_{t+h, r}^{\text{combined}} = w_{\text{lstm}, r} \cdot \hat{y}_{t+h, r}^{\text{lstm}} + w_{\text{arima}, r} \cdot \hat{y}_{t+h, r}^{\text{arima}}$$

### Training & Warm Loading Mechanics
Implemented in [`CombinedForecaster.fit()`](file://<repo>/model/combined_model.py#L45-L189):
- **Warm Path**: If prior evaluation metrics (`lstm_metrics` and `arima_metrics`) are provided, the class directly loads pre-trained checkpoints via [`self.lstm.load()`](file://<repo>/model/lstm_model.py#L319-L343) and [`self.arima.load()`](file://<repo>/model/arima_model.py#L214-L237), eliminating duplicate model training.
- **Cold Path**: If metrics are missing or weights not found, it trains both models sequentially from scratch on `data`.
- **Evaluation Segment**: The combined predictor is validated across a rolling evaluation segment of $\min(200, \max(50, 0.15 \times N))$ steps using window $W = 20$ and horizon $H = 5$.

### Typical Weight Allocation
| Resource Signal | LSTM Weight ($w_{\text{lstm}}$) | ARIMA Weight ($w_{\text{arima}}$) | Rationale |
|-----------------|---------------------------------|-----------------------------------|-----------|
| **CPU** | ~0.36 – 0.45 | ~0.55 – 0.64 | Autoregressive stabilization damps rapid high-frequency noise. |
| **Memory** | ~0.50 | ~0.50 | Both models track smoothed inertial growth equally well. |
| **Network** | ~0.49 | ~0.51 | Balanced blend between Poisson spike capture and baseline drift. |

### Persisted Artifacts
- `model/saved_models/combined_meta.json`:
  ```json
  {
    "weights": {
      "lstm": {
        "cpu": 0.3625,
        "memory": 0.5011,
        "network": 0.4855
      },
      "arima": {
        "cpu": 0.6375,
        "memory": 0.4989,
        "network": 0.5145
      }
    }
  }
  ```

---

## 7. Anomaly Detector

- **Source File**: [`model/anomaly_detector.py`](file://<repo>/model/anomaly_detector.py)
- **Primary Class**: [`AnomalyDetector`](file://<repo>/model/anomaly_detector.py#L27-L187)
- **Detection Methods**: [`detect()`](file://<repo>/model/anomaly_detector.py#L96-L130), [`detect_batch()`](file://<repo>/model/anomaly_detector.py#L132-L149)

### Dual-Strategy Detection Engine
To guarantee high sensitivity across both short-term temporal spikes and multivariate distribution anomalies, the subsystem employs an **inclusive OR** composite strategy:

$$\text{IsAnomaly}(\mathbf{x}_t) = \text{Flag}_{\text{Z-Score}}(\mathbf{x}_t) \lor \text{Flag}_{\text{IForest}}(\mathbf{x}_t)$$

```mermaid
flowchart LR
    INPUT["Incoming Observation x_t ∈ ℝ^3"]
    HIST["History Buffer (Window=30)"]
    Z["Rolling Z-Score<br/>(μ_r, σ_r over 30 steps)"]
    IF["Isolation Forest<br/>(200 Trees, Contamination=5%)"]
    OR{"Logical OR"}
    ALERT["Anomaly Flag: TRUE"]
    NORM["Anomaly Flag: FALSE"]

    INPUT --> HIST --> Z
    INPUT --> IF
    Z -->|"max |z_r| > 3.0"| OR
    IF -->|"Path length score == -1"| OR
    OR -->|At least one fires| ALERT
    OR -->|Neither fires| NORM
```

#### Strategy 1: Rolling Local Z-Score
- **History Window**: Sliding window of $W_z = 30$ observations stored in `_history`.
- **Per-Channel Standardization**:
  $$\mu_r = \frac{1}{W_z} \sum_{i=0}^{W_z-1} x_{t-i, r}, \quad \sigma_r = \sqrt{\frac{1}{W_z} \sum_{i=0}^{W_z-1} (x_{t-i, r} - \mu_r)^2} + 10^{-8}$$
- **Condition**: An anomaly is triggered if any channel exceeds threshold $\tau_z = 3.0$:
  $$\text{Flag}_{\text{Z-Score}}(\mathbf{x}_t) = \exists r \in \{\text{cpu}, \text{mem}, \text{net}\} : \frac{|x_{t, r} - \mu_r|}{\sigma_r} > 3.0$$

#### Strategy 2: Multivariate Isolation Forest
- **Parameters**: `n_estimators = 200`, `contamination = 0.05` (5%), `random_state = 42`, `n_jobs = -1`.
- **Mechanism**: Builds an ensemble of 200 isolation trees over the joint 3D resource space. Observations requiring significantly fewer random splits to isolate obtain an anomaly score $s(\mathbf{x}, n) < 0.5$, producing prediction output $-1$.

### Closed-Loop Scheduler Integration
Integrated within [`PredictiveScheduler.decide()`](file://<repo>/model/predictive_scheduler.py#L157-L173):
- Under nominal conditions, proactive scaling triggers when forecasted utilization exceeds default thresholds:
  $$\theta_{\text{cpu}} = 65\%, \quad \theta_{\text{mem}} = 65\%, \quad \theta_{\text{net}} = 70\%$$
- When $\text{IsAnomaly}(\mathbf{x}_t) = \text{True}$, the scheduler temporarily **lowers all scale-up thresholds by 10%**:
  $$\theta_{\text{cpu}} \leftarrow 0.90 \times 65\% = 58.5\%$$
  $$\theta_{\text{mem}} \leftarrow 0.90 \times 65\% = 58.5\%$$
  $$\theta_{\text{net}} \leftarrow 0.90 \times 70\% = 63.0\%$$
- **Operational Impact**: Prevents severe SLA breaches and resource starvation caused by sudden demand bursts before multi-step ML predictions can fully catch up.

### Persisted Artifacts
- `model/saved_models/anomaly_iforest.pkl`: Serialized `IsolationForest` estimator.
- `model/saved_models/anomaly_meta.json`:
  ```json
  {
    "z_threshold": 3.0,
    "rolling_window": 30,
    "contamination": 0.05
  }
  ```

---

## 8. Unified Inference Module

- **Source File**: [`model/inference.py`](file://<repo>/model/inference.py)
- **Primary Function**: [`predict()`](file://<repo>/model/inference.py#L72-L131)
- **Batch Evaluation**: [`predict_all()`](file://<repo>/model/inference.py#L134-L142)
- **State Management**: [`model_is_ready()`](file://<repo>/model/inference.py#L145-L157), [`invalidate_cache()`](file://<repo>/model/inference.py#L164-L171)

### Common Inference Contract
The inference module abstracts all model-specific preprocessing, tensor conversions, scaling, and output reshaping behind a unified entry point:

```python
from model.inference import predict

# window: np.ndarray of shape (20, 4)
forecast = predict(model_type="combined", window=current_window)
```

#### Standard Return Schema
Regardless of whether the underlying engine is Scikit-learn (GBR), PyTorch (LSTM), Statsmodels (ARIMA), or the Ensemble (Combined), the returned structure is guaranteed:
```json
{
  "cpu":     [62.1402, 64.8812, 68.3091, 71.0425, 73.1890],
  "memory":  [55.2014, 56.4410, 58.0019, 59.8821, 61.3411],
  "network": [48.1120, 52.3401, 55.7892, 53.1102, 50.4419]
}
```
All forecasted values are bounded to physical limits $[0.0, 100.0]\%$ using `np.clip` and rounded to 4 decimal places.

### Singleton Cache Management
To avoid repeatedly loading multi-megabyte checkpoints into memory across web API requests, models are cached in the module-level dictionary `_models`.
When retraining completes, [`invalidate_cache()`](file://<repo>/model/inference.py#L164-L171) is invoked to force reload on the next prediction cycle.

---

## 9. Evaluation Metrics & Model Comparison

- **Evaluation Scripts**: [`model/evaluate.py`](file://<repo>/model/evaluate.py), [`backend/ml_model/services.py`](file://<repo>/backend/ml_model/services.py)

### Mathematical Metric Definitions

#### 1. Coefficient of Determination ($R^2$)
Measures the proportion of variance explained by model forecasts:

$$R^2 = 1 - \frac{\sum_{i=1}^N (y_i - \hat{y}_i)^2}{\sum_{i=1}^N (y_i - \bar{y})^2}$$

Reported per resource (`cpu_r2`, `memory_r2`, `network_r2`) and globally across all pooled predictions (`r2`).

#### 2. Root Mean Squared Error (RMSE)
Measures the square root of the average squared errors:

$$\text{RMSE} = \sqrt{\frac{1}{N} \sum_{i=1}^N (y_i - \hat{y}_i)^2}$$

#### 3. Mean Absolute Error (MAE)
Quantifies linear deviation in resource percentage points:

$$\text{MAE} = \frac{1}{N} \sum_{i=1}^N |y_i - \hat{y}_i|$$

#### 4. Relative Tolerance Accuracy ($\text{Acc}_{10\%}$)
Used by the frontend dashboards and model comparison views. Defined as the fraction of predictions falling within a **10% relative tolerance band** of the ground truth:

$$\text{Acc}_{10\%} = \frac{1}{N} \sum_{i=1}^N \mathbb{I}\left( |y_i - \hat{y}_i| \le 0.10 \cdot |y_i| + 10^{-3} \right)$$

### Model Performance Comparison Matrix
Derived from benchmark evaluations across combined workload patterns:

| Model | CPU $R^2$ | Memory $R^2$ | Network $R^2$ | Overall $R^2$ | Overall RMSE | Overall MAE | Relative Acc (10%) | Latency (Inference) |
|---|---|---|---|---|---|---|---|---|
| **GBR** | 0.9638 | 0.9427 | 0.8341 | **0.9158** | 7.997 | 5.161 | ~88.4% | ~1.8 ms |
| **LSTM** | **0.9632** | **0.9520** | **0.8657** | **0.9287** | 7.893 | 5.326 | **~89.6%** | ~4.2 ms |
| **ARIMA** | 0.8741 | 0.5911 | 0.2185 | 0.5624 | 7.127 | 5.144 | ~74.2% | ~28.5 ms |
| **Combined** | 0.6188 | 0.3134 | 0.0907 | 0.4698 | **5.789** | **4.267** | ~82.1% | ~32.0 ms |

> [!NOTE]
> - **GBR & LSTM** exhibit superior correlation ($R^2 > 0.91$), making them optimal for capturing non-linear workload shapes.
> - **Combined Ensemble** achieves the lowest overall RMSE (5.789) and MAE (4.267) by dampening extremes via its inverse-RMSE weighting formula.
> - **ARIMA** delivers low point error on stationary workloads, but exhibits lower $R^2$ on bursty network signals due to non-stationary Poisson surges.

---

## 10. Artifact Summary & Persistence

All trained models, scalers, and configuration metadata are stored under `model/saved_models/`:

| Artifact File | Component | Format | Description |
|---|---|---|---|
| `gbr_model.pkl` | GBR | Joblib Pickle | 15 trained `GradientBoostingRegressor` estimators. |
| `scaler.pkl` | GBR | Joblib Pickle | Scikit-learn `MinMaxScaler` for GBR inputs. |
| `gbr_meta.json` | GBR | JSON | Dimension metadata (`window=20`, `horizon=5`, `features=3`). |
| `lstm_model.pt` | LSTM | PyTorch Checkpoint | State dict with weights for 2-layer LSTM and linear heads. |
| `lstm_scaler.pkl` | LSTM | Joblib Pickle | Dedicated `MinMaxScaler` for PyTorch tensor pipelines. |
| `lstm_meta.json` | LSTM | JSON | Model hyperparameters (`hidden=128`, `layers=2`, etc.). |
| `arima_meta.json` | ARIMA | JSON | Best $(p, d, q)$ order selected per resource channel. |
| `arima_history.pkl` | ARIMA | Joblib Pickle | Retained sequential context for multi-step statsmodels forecasting. |
| `combined_meta.json` | Combined | JSON | Calculated inverse-RMSE weights for LSTM and ARIMA per channel. |
| `anomaly_iforest.pkl` | Anomaly | Joblib Pickle | Fitted `IsolationForest` estimator with 200 trees. |
| `anomaly_meta.json` | Anomaly | JSON | Configuration (`z_threshold=3.0`, `window=30`, `contamination=0.05`). |
| `training_summary.json` | Master Pipeline | JSON | Complete execution summary containing metrics for all trained models. |

### Running the Training Pipeline
To retrain all models sequentially and update all artifacts, run [`model/train_all.py`](file://<repo>/model/train_all.py):

```bash
python model/train_all.py
```
This executes the 5-stage sequential training routine:
1. `[1/5] GBR` (MultiOutputRegressor)
2. `[2/5] LSTM` (Multi-Resource PyTorch Model)
3. `[3/5] ARIMA` (Per-Channel AIC Grid Search)
4. `[4/5] Combined` (Per-Resource Weighted Ensemble)
5. `[5/5] AnomalyDetector` (Isolation Forest + Rolling Z-Score)
