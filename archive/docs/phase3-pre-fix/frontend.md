# Frontend Architecture & Technical Documentation

The frontend of **ML-Based Adaptive Cloud Resource Scheduling** is a high-performance single-page application (SPA) built with **React 19** and **Vite 8**. It functions as an academic research dashboard designed for evaluating Bitbrains multi-resource cloud workload forecasting (CPU, Memory, Network I/O, Disk I/O), comparing reactive vs. predictive resource scheduling, inspecting anomaly detection signals, and conducting statistical validation across experimental runs.

---

## Table of Contents

1. [Architectural Overview](#architectural-overview)
2. [Tech Stack & Dependencies](#tech-stack--dependencies)
3. [Project Directory Structure](#project-directory-structure)
4. [Application Shell & Routing Architecture](#application-shell--routing-architecture)
5. [Navigation Architecture (Sidebar)](#navigation-architecture-sidebar)
6. [API Service Layer](#api-service-layer)
7. [Comprehensive Page Documentation](#comprehensive-page-documentation)
   - [1. DashboardPage (`/`)](#1-dashboardpage-)
   - [2. SimulationPage (`/simulation`)](#2-simulationpage-simulation)
   - [3. RealWorldDatasetPage (`/real-world`)](#3-realworlddatasetpage-real-world)
   - [4. TrainingPage (`/training`)](#4-trainingpage-training)
   - [5. FindingsPage (`/findings`)](#5-findingspage-findings)
   - [6. ModelComparisonPage (`/comparison`)](#6-modelcomparisonpage-comparison)
   - [7. StatisticalValidationPage (`/statistical-validation`)](#7-statisticalvalidationpage-statistical-validation)
   - [8. MetricsPage (`/metrics`)](#8-metricspage-metrics)
   - [9. LogsPage (`/logs`)](#9-logspage-logs)
   - [10. AnomalyLogPage (`/anomaly`)](#10-anomalylogpage-anomaly)
8. [Data Visualization Components](#data-visualization-components)
   - [WorkloadChart](#workloadchart)
   - [ForecastChart](#forecastchart)
   - [ComparisonChart](#comparisonchart)
   - [BarCompareChart](#barcomparechart)
   - [RadarChart](#radarchart)
9. [Design System & Styling](#design-system--styling)
10. [Build & Environment Configuration](#build--environment-configuration)
11. [Developer Workflows & Operational Guide](#developer-workflows--operational-guide)

---

## Architectural Overview

The frontend serves as the primary visual interface and experimental control plane for the research project. Designed according to academic publication standards, the interface features a monochrome dark theme with high-contrast data visualization, strict typographic hierarchy, and direct interactive access to the underlying Django REST API backend.

```mermaid
flowchart TD
    subgraph Client ["Frontend Client (React 19 + Vite 8)"]
        direction TB
        Main["main.jsx (Root Entry)"] --> App["App.jsx (Router & Shell)"]
        App --> Sidebar["Sidebar.jsx (Navigation & Liveness)"]
        App --> Pages["10 Dashboard Pages"]
        Pages --> Charts["5 Chart.js Visualization Components"]
        Pages --> APILayer["services/api.js (Axios Client)"]
    end

    subgraph Backend ["Backend Services (Django REST Framework :8000)"]
        direction TB
        APILayer -->|/api/simulation/*| SimAPI["Simulation Endpoints"]
        APILayer -->|/api/scheduler/*| SchedAPI["Scheduler Endpoints"]
        APILayer -->|/api/ml/*| MLAPI["Machine Learning Endpoints"]
        APILayer -->|/api/metrics/*| MetAPI["Metrics Endpoints"]
        APILayer -->|/api/evaluation/*| EvalAPI["Evaluation Endpoints"]
        APILayer -->|/api/anomaly/*| AnomAPI["Anomaly Endpoints"]
    end
```

### Core Design Principles

1. **Academic Publication Aesthetic**: Clean monochrome dark palette (`#000000` base, `#111111` cards, `#e5e5e5` typography) inspired by formal IEEE/ACM publications. Visual distinctions rely on line styles (solid, dashed, dotted) and luminosity rather than saturated hues alone.
2. **Multi-Resource Data Density**: Supports simultaneous inspection of three correlated workload dimensions: **CPU Utilization (%)**, **Memory Usage (%)**, and **Network I/O (MB/s)**.
3. **Direct Experimental Reproducibility**: User interfaces expose random seeds, trace start indices, sequence lengths, and execution counts. Experiments can be persisted, replayed from saved runs, or exported directly as PNG charts or raw CSV tables.
4. **Resilient Long-Running Requests**: Built-in 300-second (5-minute) timeout handling and asynchronous polling support sequential training of deep learning (LSTM) and statistical (ARIMA grid search) models.

---

## Tech Stack & Dependencies

All dependencies are pinned in [`frontend/package.json`](file://<repo>/frontend/package.json):

### Production Dependencies

| Package | Version | Purpose & Rationale |
| :--- | :--- | :--- |
| **`react`** | `^19.2.5` | Core UI library providing reactive state management and concurrent rendering. |
| **`react-dom`** | `^19.2.5` | DOM renderer for React 19. |
| **`react-router-dom`** | `^7.14.1` | Client-side declarative routing with declarative `<BrowserRouter>`, `<Routes>`, and `<NavLink>`. |
| **`axios`** | `^1.15.1` | Promise-based HTTP client with configurable baseURL, headers, and extended timeout interceptors. |
| **`chart.js`** | `^4.5.1` | High-performance HTML5 Canvas charting engine. |
| **`react-chartjs-2`** | `^5.3.1` | React bindings for Chart.js components (`<Line>`, `<Bar>`, `<Radar>`). |
| **`lucide-react`** | `^1.8.0` | Feather-derived vector icon set for clean navigational glyphs. |
| **`react-hot-toast`** | `^2.6.0` | Lightweight notification toast system for non-blocking feedback. |

### Development Dependencies

| Package | Version | Purpose |
| :--- | :--- | :--- |
| **`vite`** | `^8.0.9` | ESM-native build tool and local development server with instantaneous HMR. |
| **`@vitejs/plugin-react`** | `^6.0.1` | Vite plugin providing Fast Refresh and JSX transformation via Babel/Oxc. |
| **`eslint`** | `^9.39.4` | Static code analysis and linting engine. |
| **`eslint-plugin-react-hooks`** | `^7.1.1` | Enforces Rules of Hooks and exhaustive dependency declarations. |
| **`eslint-plugin-react-refresh`** | `^0.5.2` | Validates components for hot-reloading safety. |

---

## Project Directory Structure

```
frontend/
├── dist/                          # Production distribution output
├── public/                        # Static assets (favicons, SVG icons)
│   ├── favicon.svg
│   └── icons.svg
├── src/
│   ├── assets/                    # Bundled graphics (hero images, logos)
│   ├── charts/                    # Reusable Chart.js components
│   │   ├── BarCompareChart.jsx    # Model metric & overload grouped bar charts
│   │   ├── ComparisonChart.jsx    # Reactive vs. predictive schedule overlays
│   │   ├── ForecastChart.jsx      # Multi-line time series forecasts vs. actual
│   │   ├── RadarChart.jsx         # Multi-dimensional model capability spider chart
│   │   └── WorkloadChart.jsx      # Multi-resource time series line visualizer
│   ├── components/                # Layout and structural widgets
│   │   └── Sidebar.jsx            # 3-tier research navigation with live status
│   ├── pages/                     # Routed view components
│   │   ├── AnomalyLogPage.jsx     # Rolling Z-score & Isolation Forest audit log
│   │   ├── ComparisonPage.jsx     # Legacy scheduler comparison view
│   │   ├── DashboardPage.jsx      # Research overview, hypothesis & summary KPIs
│   │   ├── FindingsPage.jsx       # Overload reductions, PNG charts & saved runs
│   │   ├── LogsPage.jsx           # Step-by-step scheduler and action event log
│   │   ├── MetricsPage.jsx        # Global metrics aggregate table & filters
│   │   ├── ModelComparisonPage.jsx# Head-to-head GBR/LSTM/ARIMA/Combined metrics
│   │   ├── RealWorldDatasetPage.jsx# Bitbrains GWA-T-12 trace visualizer
│   │   ├── SimulationPage.jsx     # Synthetic workload generator & Live Mode
│   │   ├── StatisticalValidationPage.jsx # Multi-run Monte Carlo validation & CSV export
│   │   └── TrainingPage.jsx       # Individual & batch model training controls
│   ├── services/
│   │   └── api.js                 # Axios instance and organized domain API clients
│   ├── styles/
│   │   └── global.css             # Monochrome research design system & tokens
│   ├── App.jsx                    # Routing table and layout shell
│   └── main.jsx                   # Application DOM mount entry point
├── eslint.config.js               # Flat ESLint configuration
├── index.html                     # HTML5 single-page application template
├── package.json                   # Dependency definitions and scripts
└── vite.config.js                 # Vite bundler configuration
```

---

## Application Shell & Routing Architecture

### Entry Point: [`main.jsx`](file://<repo>/frontend/src/main.jsx)

Initializes React 19's concurrent root using `createRoot` and wraps [`App.jsx`](file://<repo>/frontend/src/App.jsx) in `<StrictMode>`:

```jsx
import { StrictMode } from 'react'
import { createRoot } from 'react-dom/client'
import App from './App.jsx'

createRoot(document.getElementById('root')).render(
  <StrictMode>
    <App />
  </StrictMode>,
)
```

### Application Shell: [`App.jsx`](file://<repo>/frontend/src/App.jsx)

Defines client-side navigation using `react-router-dom`'s `<BrowserRouter>`, houses the fixed layout container (`.app-shell`), and renders global toast notifications via `<Toaster>`.

```jsx
<BrowserRouter>
  <div className="app-shell">
    <Sidebar />
    <main className="main-content">
      <Routes>
        <Route path="/"                       element={<DashboardPage />} />
        <Route path="/simulation"             element={<SimulationPage />} />
        <Route path="/real-world"             element={<RealWorldDatasetPage />} />
        <Route path="/training"               element={<TrainingPage />} />
        <Route path="/findings"               element={<FindingsPage />} />
        <Route path="/comparison"             element={<ModelComparisonPage />} />
        <Route path="/statistical-validation" element={<StatisticalValidationPage />} />
        <Route path="/metrics"                element={<MetricsPage />} />
        <Route path="/logs"                   element={<LogsPage />} />
        <Route path="/anomaly"                element={<AnomalyLogPage />} />
      </Routes>
    </main>
  </div>
  <Toaster position="top-right" toastOptions={{ ... }} />
</BrowserRouter>
```

#### Routing Table Summary

| Path | Component | Section Category | Primary Purpose |
| :--- | :--- | :--- | :--- |
| `/` | [`DashboardPage`](file://<repo>/frontend/src/pages/DashboardPage.jsx) | **Research** | Executive summary, hypothesis H0, model statuses, and novel contributions. |
| `/simulation` | [`SimulationPage`](file://<repo>/frontend/src/pages/SimulationPage.jsx) | **Experiment** | Bitbrains four-resource workload preview and Live Mode. |
| `/real-world` | [`RealWorldDatasetPage`](file://<repo>/frontend/src/pages/RealWorldDatasetPage.jsx) | **Experiment** | Bitbrains GWA-T-12 trace preview and extraction. |
| `/training` | [`TrainingPage`](file://<repo>/frontend/src/pages/TrainingPage.jsx) | **Experiment** | Trigger training runs for GBR, LSTM, ARIMA, or Combined models; history view. |
| `/findings` | [`FindingsPage`](file://<repo>/frontend/src/pages/FindingsPage.jsx) | **Results** | Core scheduler evaluation (reactive vs. predictive), overload reductions, PNG export. |
| `/comparison` | [`ModelComparisonPage`](file://<repo>/frontend/src/pages/ModelComparisonPage.jsx) | **Results** | Four-way model comparison with multi-resource R² breakdown, radar, and bar charts. |
| `/statistical-validation` | [`StatisticalValidationPage`](file://<repo>/frontend/src/pages/StatisticalValidationPage.jsx) | **Results** | Multi-run (e.g., 20 runs) Monte Carlo validation, pairwise t-tests, and CSV export. |
| `/metrics` | [`MetricsPage`](file://<repo>/frontend/src/pages/MetricsPage.jsx) | **Results** | Global KPIs, per-pattern run logs, and granular utilization table. |
| `/logs` | [`LogsPage`](file://<repo>/frontend/src/pages/LogsPage.jsx) | **Results** | Step-by-step scheduler action inspection (`scale_up`, `scale_down`, `hold`). |
| `/anomaly` | [`AnomalyLogPage`](file://<repo>/frontend/src/pages/AnomalyLogPage.jsx) | **Results** | Real-time audit log of Rolling Z-Score and Isolation Forest anomaly detections. |

---

## Navigation Architecture (Sidebar)

File: [`frontend/src/components/Sidebar.jsx`](file://<repo>/frontend/src/components/Sidebar.jsx)

The [`Sidebar`](file://<repo>/frontend/src/components/Sidebar.jsx#L23-L67) component is fixed to the left viewport boundary (`240px` wide). It structures the application into three scientific phases:

```mermaid
graph TD
    subgraph SidebarNav ["Sidebar Navigation Hierarchy"]
        R["1. Research"] --> O["Overview (/)"]
        E["2. Experiment"] --> S["Workload Simulation (/simulation)"]
        E --> RW["Real-World Datasets (/real-world)"]
        E --> MT["Model Training (/training)"]
        RES["3. Results"] --> F["Findings (/findings)"]
        RES --> MC["Models Comparison (/comparison)"]
        RES --> SV["Statistical Validation (/statistical-validation)"]
        RES --> M["Metrics (/metrics)"]
        RES --> RL["Run Logs (/logs)"]
        RES --> AL["Anomaly Log (/anomaly)"]
    end
```

### Key Elements of `Sidebar.jsx`:
- **Active Route Highlighting**: Uses `NavLink` with functional `className={({ isActive }) => ...}` to apply `.active` styling (`border: 1px solid var(--border)` and `background: var(--accent-glow)`).
- **Backend Online Indicator**: Features a continuous pulsing CSS animation (`.pulse-dot`) signaling active server connectivity.
- **Model & Signal Tags**: Displays active model architectures (LSTM · ARIMA · Combined · GBR) and managed resource dimensions (CPU · Memory · Network I/O · Disk I/O).

---

## API Service Layer

File: [`frontend/src/services/api.js`](file://<repo>/frontend/src/services/api.js)

The API layer is built on a single pre-configured Axios instance ([`api`](file://<repo>/frontend/src/services/api.js#L6-L10)).

### Configuration
- **Base URL**: Defaults to `http://localhost:8000/api`, overridable via Vite's `VITE_API_URL` environment variable:
  ```javascript
  const BASE_URL = import.meta.env.VITE_API_URL || 'http://localhost:8000/api';
  ```
- **Extended Timeout**: Set to `300,000ms` (5 minutes) to accommodate long-running deep learning training sessions (`train-all` or 150-epoch LSTM fitting).
- **Content Type**: `application/json` default request headers.

### API Client Groups

#### 1. [`simulationAPI`](file://<repo>/frontend/src/services/api.js#L13-L21)
Manages synthetic workload generation and real-world trace data extraction.
- `generate(data)`: `POST /simulation/generate/` — Creates a new workload run given pattern, steps, seed, and optional label.
- `listRuns()`: `GET /simulation/runs/` — Lists all stored workload runs.
- `getRun(id)`: `GET /simulation/runs/{id}/` — Fetches a specific Bitbrains workload run with CPU, memory, network, and disk data points.
- `deleteRun(id)`: `DELETE /simulation/runs/{id}/` — Deletes a workload run from SQLite.
- `previewTrace(pattern, steps, seed)`: `GET /simulation/trace-preview/` — Queries a downsampled trace preview for Google or Alibaba datasets.

#### 2. [`schedulerAPI`](file://<repo>/frontend/src/services/api.js#L24-L30)
Executes resource scheduling algorithms.
- `runReactive(data)`: `POST /scheduler/reactive/` — Runs threshold-based reactive autoscaling.
- `runPredictive(data)`: `POST /scheduler/predictive/` — Runs ML-based proactive scheduling.
- `compare(data)`: `POST /scheduler/compare/` — Executes reactive and predictive schedulers simultaneously on identical workloads and returns side-by-side results.
- `listRuns()`: `GET /scheduler/runs/` — Retrieves historical scheduler run headers.
- `getRun(id)`: `GET /scheduler/runs/{id}/` — Retrieves detailed run records including per-step actions.

#### 3. [`mlAPI`](file://<repo>/frontend/src/services/api.js#L33-L44)
Manages machine learning model training, inference, and accuracy validation.
- `train(data)`: `POST /ml/train/` — Trains a specific model (`gbr`, `lstm`, `arima`, or `combined`).
- `trainAll()`: `POST /ml/train/` with `{ model_type: 'all' }` — Sequentially trains all four models.
- `status()`: `GET /ml/status/` — Checks model readiness flags, validation metrics ($R^2$, RMSE, MAE), and ensemble weights.
- `history(mt)`: `GET /ml/history/` — Returns model training logs filtered by model type.
- `predict(data)`: `POST /ml/predict/` — Single-model 5-step ahead multi-resource inference.
- `predictAll(data)`: `POST /ml/predict-all/` — Multi-model concurrent inference.
- `compareModels(data)`: `POST /ml/compare-models/` — Runs comprehensive accuracy comparison across all four models for a given workload.
- `comparisonList()`: `GET /ml/compare-models/` — Retrieves historical model comparison runs.
- `runStatisticalValidation(data)`: `POST /ml/statistical-validation/` — Runs $N$ independent Monte Carlo evaluations across varying seeds.
- `getStatisticalValidation()`: `GET /ml/statistical-validation/` — Retrieves results from previous statistical validation runs.

#### 4. [`metricsAPI`](file://<repo>/frontend/src/services/api.js#L47-L50)
Provides aggregated metrics across scheduling runs.
- `list(params)`: `GET /metrics/` — Lists run summaries with optional query filters (`type`, `pattern`).
- `summary()`: `GET /metrics/summary/` — Returns aggregate KPIs (total runs, average overload rate, average CPU/memory/network utilization).

#### 5. [`evaluationAPI`](file://<repo>/frontend/src/services/api.js#L53-L57)
Handles formal experimental evaluations.
- `run(data)`: `POST /evaluation/run/` — Evaluates and records overload reduction percentages.
- `list()`: `GET /evaluation/` — Retrieves saved evaluation benchmark records.
- `comparison(pattern)`: `GET /evaluation/comparison/` — Retrieves comparative performance records for a specific workload pattern.

#### 6. [`anomalyAPI`](file://<repo>/frontend/src/services/api.js#L60-L63)
Provides inspection logs for anomaly detection subsystems.
- `logs()`: `GET /anomaly/logs/` — Retrieves the latest 500 anomaly detection records.
- `summary()`: `GET /anomaly/summary/` — Retrieves aggregated anomaly metrics (total checked, anomaly rate, Z-score flags, Isolation Forest flags).

---

## Comprehensive Page Documentation

### 1. DashboardPage (`/`)
- **File**: [`frontend/src/pages/DashboardPage.jsx`](file://<repo>/frontend/src/pages/DashboardPage.jsx)
- **Primary Function**: Serves as the executive summary and research hub, presenting the research hypothesis ($H_0$), active model training statuses, key scheduler findings, novel contributions, and experimental methodology.
- **State & Hooks**:
  - `mlStatus`: Holds the response from `mlAPI.status()`.
  - `metrics`: Holds aggregate summary statistics from `metricsAPI.summary()`.
  - `loading`: Manages initial spinner states.
  - Automatically polls every 30 seconds via `setInterval` within `useEffect`.
- **UI Sections**:
  1. *Research Hypothesis Card*: Formulates the core motivation: replacing reactive autoscaling (which suffers from 30–120s provisioning lags) with ML-based multi-resource proactive scheduling. States the null hypothesis $H_0$.
  2. *Proposed Models Status Card*: Displays status badges (Trained / Untrained) and global metrics ($R^2$, Accuracy, RMSE, MAE) for LSTM, ARIMA, Combined, and GBR.
  3. *Model Accuracy Summary Table*: Displays multidimensional $R^2$ scores broken down into Overall $R^2$, Accuracy, CPU $R^2$, Memory $R^2$, Network $R^2$, and RMSE.
  4. *Key Findings KPI Grid*: Shows Reactive Overload Rate vs. Predictive Overload Rate, calculating the percentage Overload Reduction against target benchmarks (40–60%).
  5. *Novel Contributions*: Details Phase 2 advances: Multi-Resource Forecasting ($20 \times 3 \rightarrow 5 \times 3$), Per-Resource Ensemble Weights, Anomaly-Aware Scheduling, and Rate-of-Change Spike Detection.
  6. *Methodology Walkthrough*: Outlines the 3-step experimental pipeline (Simulation $\rightarrow$ Training $\rightarrow$ Evaluation).

---

### 2. SimulationPage (`/simulation`)
- **File**: [`frontend/src/pages/SimulationPage.jsx`](file://<repo>/frontend/src/pages/SimulationPage.jsx)
- **Primary Function**: Allows researchers to configure, generate, visualize, and manage synthetic multi-resource workload patterns (CPU, Memory, Network I/O).
- **Workload Patterns Supported**:
  - `gradual`: Steadily increasing load modeling long-term user growth.
  - `spike`: Sudden sharp bursts simulating flash crowds or DDoS events.
  - `periodic`: Diurnal sinusoidal cycles matching regular business-hours traffic.
  - `combined`: Multi-component realistic traffic blending trend, periodicity, and noise.
- **Key Features**:
  - **Live Mode Animation**: Features an interactive checkbox that renders data points sequentially at 80ms intervals using `useRef` intervals, simulating real-time streaming workload ingestion.
  - **Multi-Resource Plotting**: Renders CPU (solid line), Memory (dashed line), and Network I/O (dotted line) within [`WorkloadChart`](file://<repo>/frontend/src/charts/WorkloadChart.jsx).
  - **Run Management**: Lists saved runs in a structured table with direct selection, parameter inspection, and deletion controls.

---

### 3. RealWorldDatasetPage (`/real-world`)
- **File**: [`frontend/src/pages/RealWorldDatasetPage.jsx`](file://<repo>/frontend/src/pages/RealWorldDatasetPage.jsx)
- **Primary Function**: Integrates real-world enterprise cloud cluster traces into the scheduler evaluation pipeline.
- **Supported Datasets**:
  - `bitbrains_trace`: Real-world CPU, memory, network, and disk telemetry from the Bitbrains GWA-T-12 fastStorage trace.
- **Workflow & Interaction**:
  - Automatically queries `simulationAPI.previewTrace` on selection, rendering a downsampled preview of the raw trace.
  - Allows researchers to specify a **Start Index** and **Number of Steps to Extract** (up to 10,000 steps).
  - Clicking **Extract Selection to Database** persists the selected slice as a reusable `WorkloadRun` record.

---

### 4. TrainingPage (`/training`)
- **File**: [`frontend/src/pages/TrainingPage.jsx`](file://<repo>/frontend/src/pages/TrainingPage.jsx)
- **Primary Function**: Control center for training individual machine learning models or triggering batch training across all four architectures.
- **Architectures Configured**:
  - `lstm`: 2-layer LSTM ($hidden=128$) with Batch Normalization. Input: $20 \times 3$, Output: $5 \times 3$. Trained for 150 epochs with cosine annealing learning rate schedules.
  - `arima`: Per-channel statistical ARIMA with automatic $(p,d,q)$ order selection using AIC grid search across 32 parameter combinations per resource.
  - `combined`: Adaptive hybrid ensemble combining LSTM and ARIMA using per-resource inverse-RMSE error weighting.
  - `gbr`: Baseline `MultiOutputRegressor(GradientBoostingRegressor)` with 200 estimators and $max\_depth=5$.
- **UI Elements**:
  - **Train All Models**: Global trigger that sequentially trains GBR $\rightarrow$ LSTM $\rightarrow$ ARIMA $\rightarrow$ Combined in a single batch (~3 minutes total execution).
  - **Model Cards**: Displays live metric tiles for $R^2$, Accuracy, RMSE, MAE, individual channel $R^2$ scores (CPU, MEM, NET), and dynamic weights ($W_{LSTM}$, $W_{ARIMA}$).
  - **Training History Table**: Displays a historical audit log of all model training runs, including status, execution timestamps, and error messages.

---

### 5. FindingsPage (`/findings`)
- **File**: [`frontend/src/pages/FindingsPage.jsx`](file://<repo>/frontend/src/pages/FindingsPage.jsx)
- **Primary Function**: The core experimental evaluation page comparing reactive vs. predictive resource scheduling and performing multi-model accuracy benchmarks.
- **Tabs**:
  1. **Scheduler Comparison Tab**:
     - *Saved Dataset Picker*: Researchers can load previously generated synthetic or real-world workloads directly from SQLite.
     - *Execution Controls*: Allows configuring workload pattern, step count (default 200), and seed (default 42).
     - *Comparative Metrics Table*: Side-by-side analysis of Overload Events, Overload Rate (%), Average Utilization (CPU, Memory, Network), Total Cost, and Scaling Action counts.
     - *Workload vs. Capacity Overlay*: Visualizes actual workload alongside reactive and predictive allocated capacity curves.
     - *Per-Resource Overload Breakdown Bar Chart*: Compares overloads across CPU, Memory, Network, and Combined events. Includes a **↓ Export PNG** button using Chart.js canvas export (`toBase64Image`).
     - *Run History Drawer*: Caches the last 10 experimental runs in browser `localStorage` (`scheduler_comparison_history`), allowing researchers to reload past results instantly.
  2. **Model Accuracy Tab**:
     - Evaluates all models on a target workload sequence.
     - Displays comprehensive multi-line forecasting charts overlaying Actual workload with LSTM, ARIMA, and Combined predictions.
     - Features an independent `model_accuracy_history` `localStorage` drawer.

---

### 6. ModelComparisonPage (`/comparison`)
- **File**: [`frontend/src/pages/ModelComparisonPage.jsx`](file://<repo>/frontend/src/pages/ModelComparisonPage.jsx)
- **Primary Function**: Comprehensive side-by-side comparison of all four forecasting models (GBR, LSTM, ARIMA, Combined) across individual resource channels.
- **Interactive Capabilities**:
  - **Model Metric Cards**: Dedicated tiles for each model displaying status, $R^2$, Accuracy, RMSE, MAE, individual channel fits, and quick **Retrain** buttons.
  - **Multi-View Chart Switcher**: Allows toggling between:
    - `forecast`: Multi-line forecast curve overlay ([`ForecastChart`](file://<repo>/frontend/src/charts/ForecastChart.jsx)).
    - `radar`: Multi-dimensional capability spider chart ([`RadarChart`](file://<repo>/frontend/src/charts/RadarChart.jsx)).
    - `bar`: Direct metric comparison bars ([`BarCompareChart`](file://<repo>/frontend/src/charts/BarCompareChart.jsx)).
  - **Model Visibility Filters**: Toggle pill buttons (`Actual`, `GBR`, `LSTM`, `ARIMA`, `Combined`) to isolate specific traces on the chart canvas.
  - **Per-Resource Performance Breakdown**: Detailed table showing CPU $R^2$/RMSE, Memory $R^2$/RMSE, and Network $R^2$/RMSE across all models.

---

### 7. StatisticalValidationPage (`/statistical-validation`)
- **File**: [`frontend/src/pages/StatisticalValidationPage.jsx`](file://<repo>/frontend/src/pages/StatisticalValidationPage.jsx)
- **Primary Function**: Conducts automated multi-run Monte Carlo experiments across random seeds to statistically validate LSTM superiority over baseline models.
- **Configurable Parameters**:
  - `nRuns`: Number of independent evaluation runs (default: 20, range: 5–50).
- **Displayed Statistical Metrics**:
  - **LSTM Win Rate**: Percentage of runs where LSTM achieved the highest $R^2$ score across all evaluated architectures.
  - **Model Mean $R^2 \pm \sigma$**: Mean and standard deviation of $R^2$ for LSTM, GBR, ARIMA, and Combined across all runs.
  - **Pairwise Comparison Cards**: Win percentages and mean accuracy differences for LSTM vs. GBR, LSTM vs. ARIMA, and LSTM vs. Combined.
  - **Bar Chart with Error Bars**: Visualizes mean $R^2$ values with standard deviation spreads.
  - **Detailed Per-Run Table & CSV Export**: Displays every individual run's seed, scores, and winner. Clicking **↓ Download CSV** generates a formatted `statistical_validation_results.csv` export via standard HTML5 blob download.

---

### 8. MetricsPage (`/metrics`)
- **File**: [`frontend/src/pages/MetricsPage.jsx`](file://<repo>/frontend/src/pages/MetricsPage.jsx)
- **Primary Function**: Comprehensive repository of historical scheduler run statistics across all experimental executions.
- **Key Components**:
  - **Global KPI Summary**: Aggregated metrics across all runs: Total Runs, Average Overload Rate, Average CPU/Memory/Network/Disk Utilization, and Average Allocated Capacity.
  - **Reactive vs. Predictive Comparison Cards**: Head-to-head comparison of baseline reactive vs. predictive performance metrics.
  - **Filter Controls**: Allows filtering historical run records by `Scheduler Type` (`reactive`, `predictive`) and `Pattern` (`gradual`, `spike`, `periodic`, `combined`).
  - **Master Records Table**: Paginated data table detailing individual runs: ID, type, pattern, step count, overload counts, overload rates, per-resource utilization, total financial cost, and scale up/down actions.

---

### 9. LogsPage (`/logs`)
- **File**: [`frontend/src/pages/LogsPage.jsx`](file://<repo>/frontend/src/pages/LogsPage.jsx)
- **Primary Function**: Step-by-step audit inspection tool detailing granular decisions made by the scheduling engine at each discrete time step.
- **Three Log Perspectives**:
  1. **Scheduler Runs Tab**: Two-column layout featuring a run selector on the left and a detailed step-by-step action log on the right ($t$, workload, capacity, CPU%, action: `scale_up`, `scale_down`, `hold`, and overload flags).
  2. **Evaluation Results Tab**: High-level comparison records showing overload reduction percentages and cost differentials between reactive and predictive approaches.
  3. **Model Evaluations Tab**: Benchmark records comparing $R^2$ metrics across GBR, LSTM, ARIMA, and Combined models.

---

### 10. AnomalyLogPage (`/anomaly`)
- **File**: [`frontend/src/pages/AnomalyLogPage.jsx`](file://<repo>/frontend/src/pages/AnomalyLogPage.jsx)
- **Primary Function**: Dedicated monitoring log for inspecting anomaly detection events across multi-resource workloads.
- **Anomaly Detection Strategies Explained**:
  - **Rolling Z-Score**: Computes rolling z-scores over a sliding 30-step window. Flags anomalies when $z > 3.0$ on any individual resource channel.
  - **Isolation Forest**: Unsupervised ensemble model trained on 3D resource space (CPU, memory, network). Configured with $5\%$ contamination and 200 estimators to detect structural anomalies across correlated dimensions.
- **UI Elements**:
  - Summary KPI cards: Total Checked, Anomalies Found, Anomaly Rate (%), Z-Score Flags, and Isolation Forest Flags.
  - Granular table detailing time step ($t$), CPU%, Memory%, Network%, Z-Score flag indicator, Isolation Forest flag indicator, final anomaly verdict, pattern, and triggering scheduler.

---

## Data Visualization Components

The application contains five Chart.js components located in [`frontend/src/charts/`](file://<repo>/frontend/src/charts). All charts register required Chart.js controllers and share a dark academic styling configuration.

### 1. WorkloadChart
- **File**: [`frontend/src/charts/WorkloadChart.jsx`](file://<repo>/frontend/src/charts/WorkloadChart.jsx)
- **Chart Type**: Multi-line chart (`react-chartjs-2` `<Line>`)
- **Used In**: [`SimulationPage`](file://<repo>/frontend/src/pages/SimulationPage.jsx), [`RealWorldDatasetPage`](file://<repo>/frontend/src/pages/RealWorldDatasetPage.jsx)
- **Props**: `records` (Array of data point objects), `title` (String, default: `'Workload Over Time'`)
- **Multi-Resource Styling**:
  - **CPU**: Solid light border (`#e5e5e5`), filled area (`rgba(229,229,229,0.05)`), border width 2px, tension 0.4.
  - **Memory**: Dashed border (`#888888`, dash pattern `[6, 3]`), unfilled, border width 1.5px.
  - **Network**: Dotted border (`#555555`, dash pattern `[2, 2]`), unfilled, border width 1.5px.

### 2. ForecastChart
- **File**: [`frontend/src/charts/ForecastChart.jsx`](file://<repo>/frontend/src/charts/ForecastChart.jsx)
- **Chart Type**: Multi-line forecast overlay (`react-chartjs-2` `<Line>`)
- **Used In**: [`FindingsPage`](file://<repo>/frontend/src/pages/FindingsPage.jsx), [`ModelComparisonPage`](file://<repo>/frontend/src/pages/ModelComparisonPage.jsx)
- **Props**: `data` (`{ timestamps, actual, lstm, arima, combined }`)
- **Line Styling**:
  - **Actual Workload**: Solid white line (`#ffffff`), border width 2px.
  - **LSTM Forecast**: Dashed gray line (`#888888`, `[6, 3]`), border width 1.5px.
  - **ARIMA Forecast**: Dotted dark-gray line (`#555555`, `[2, 2]`), border width 1.5px.
  - **Combined Ensemble**: Long-dashed silver line (`#bbbbbb`, `[10, 4]`), border width 2px.

### 3. ComparisonChart
- **File**: [`frontend/src/charts/ComparisonChart.jsx`](file://<repo>/frontend/src/charts/ComparisonChart.jsx)
- **Exports Three Distinct Sub-Charts**:
  1. [`CpuComparisonChart`](file://<repo>/frontend/src/charts/ComparisonChart.jsx#L40-L77): Overlays reactive CPU utilization (red line `#ef4444`) with predictive CPU utilization (emerald line `#10b981`).
  2. [`CapacityComparisonChart`](file://<repo>/frontend/src/charts/ComparisonChart.jsx#L79-L114): Overlays stepped capacity allocations for reactive (amber `#f59e0b`) vs. predictive (purple `#8b5cf6`).
  3. [`WorkloadComparisonChart`](file://<repo>/frontend/src/charts/ComparisonChart.jsx#L116-L163): Plots raw workload alongside scaled capacity curves (`capacity * 10`) for both scheduling approaches.

### 4. BarCompareChart
- **File**: [`frontend/src/charts/BarCompareChart.jsx`](file://<repo>/frontend/src/charts/BarCompareChart.jsx)
- **Chart Type**: Grouped bar chart (`react-chartjs-2` `<Bar>`)
- **Used In**: [`FindingsPage`](file://<repo>/frontend/src/pages/FindingsPage.jsx), [`ComparisonPage`](file://<repo>/frontend/src/pages/ComparisonPage.jsx)
- **Props**: `reactive` (Object), `predictive` (Object), `metrics` (Array of `{ key, label }`), `title` (String)
- **Visuals**: Displays rounded bars (`borderRadius: 6`) comparing Reactive (translucent red) vs. Predictive (translucent emerald) across selected metrics.

### 5. RadarChart
- **File**: [`frontend/src/charts/RadarChart.jsx`](file://<repo>/frontend/src/charts/RadarChart.jsx)
- **Chart Type**: Radar / Spider chart (`react-chartjs-2` `<Radar>`)
- **Used In**: [`ModelComparisonPage`](file://<repo>/frontend/src/pages/ModelComparisonPage.jsx)
- **Props**: `metrics` (Object containing `{ gbr, lstm, arima, combined }`)
- **Axes Normalized [0–100]**:
  - `R² Score`: Scaled $R^2 \times 100$.
  - `Accuracy`: Normalized accuracy percentage.
  - `RMSE Accuracy`: Inverted normalized root mean square error $(1 - \frac{RMSE}{\max(RMSE)}) \times 100$.
  - `MAE Accuracy`: Inverted normalized mean absolute error $(1 - \frac{MAE}{\max(MAE)}) \times 100$.
  - `Fit Quality`: Composite goodness-of-fit indicator ($R^2 \times 0.9$).

---

## Design System & Styling

File: [`frontend/src/styles/global.css`](file://<repo>/frontend/src/styles/global.css)

The dashboard styling is implemented entirely through native CSS custom properties without third-party utility CSS frameworks.

### CSS Design Tokens

```css
:root {
  --bg-base:        #000000;
  --bg-surface:     #0a0a0a;
  --bg-card:        #111111;
  --bg-card-hover:  #1a1a1a;
  --bg-input:       #0d0d0d;

  --border:         #2a2a2a;
  --border-subtle:  #1a1a1a;
  --border-strong:  #3a3a3a;

  --accent:         #ffffff;
  --accent-dim:     #888888;
  --accent-glow:    rgba(255, 255, 255, 0.06);

  --green:          #4ade80;
  --green-dim:      rgba(74, 222, 128, 0.15);
  --red:            #f87171;
  --red-dim:        rgba(248, 113, 113, 0.15);
  --yellow:         #fbbf24;
  --yellow-dim:     rgba(251, 191, 36, 0.15);

  --text-primary:   #e5e5e5;
  --text-secondary: #9a9a9a;
  --text-muted:     #555555;
  --text-accent:    #ffffff;

  --radius-sm:      4px;
  --radius-md:      8px;
  --radius-lg:      12px;

  --shadow-card:    0 1px 3px rgba(0, 0, 0, 0.5);
  --transition:     0.15s ease;
}
```

### Typography Hierarchy
- **Primary Interface Font**: `'Inter', -apple-system, BlinkMacSystemFont, sans-serif` for clean readability.
- **Monospace Font**: `'JetBrains Mono', monospace` for numerical metrics, time steps, seeds, $R^2$ values, and code references. Numbers use `font-variant-numeric: tabular-nums` to ensure stable column alignment across data tables.

### Key CSS Components
- `.app-shell`: Top-level flexbox container establishing the fixed-sidebar, fluid-content layout.
- `.card` & `.research-card`: Contained content panels with subtle 1px border lines and dark background fill.
- `.kpi-card`: Metric cards with color-coded accent indicator borders.
- `.badge`: Inline tags supporting variants `.badge-blue`, `.badge-green`, `.badge-red`, `.badge-yellow`, and `.badge-purple`.
- `.btn`: Standardized button styles (`.btn-primary`, `.btn-outline`, `.btn-success`, `.btn-danger`, `.btn-sm`, `.btn-lg`).
- `.pulse-dot`: Animated green status beacon indicating active backend connectivity.
- Responsive breakpoints collapse multi-column grids (`.grid-2`, `.grid-3`) to single columns below `768px`, while hiding the sidebar on mobile devices.

---

## Build & Environment Configuration

### Vite Configuration: [`vite.config.js`](file://<repo>/frontend/vite.config.js)

```javascript
import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

export default defineConfig({
  plugins: [react()],
})
```

### Environment Variables

| Variable | Default Value | Description |
| :--- | :--- | :--- |
| `VITE_API_URL` | `http://localhost:8000/api` | Base URL used by the Axios client to communicate with the Django backend. |

For production deployments or custom network topologies, create a `frontend/.env` file:
```bash
VITE_API_URL=https://api.yourdomain.com/api
```

---

## Developer Workflows & Operational Guide

### Prerequisites
- Node.js (version 20.x or later recommended; manageable via `nvm`)
- npm (version 10.x or later)

### Installation

```bash
# Navigate to the frontend directory
cd <repo>/frontend

# Install dependencies
npm install
```

### Development Server

Run the development server with Hot Module Replacement (HMR):

```bash
# Using root Makefile target
make frontend

# Or directly from the frontend directory
cd frontend && npm run dev
```

The Vite development server will start on:
```
http://localhost:5173/
```

### Production Build

Create an optimized, minified production build:

```bash
cd frontend && npm run build
```

This compiles static assets into the `frontend/dist/` directory, ready to be served by Nginx, Caddy, or Django's static file handler.

To preview the production build locally:

```bash
cd frontend && npm run preview
```

### Code Quality & Linting

Run ESLint to check for code quality and React hook rule compliance:

```bash
cd frontend && npm run lint
```

### Troubleshooting Common Issues

1. **Backend Connectivity Issues (`Network Error` / `ERR_CONNECTION_REFUSED`)**:
   - Ensure the Django REST API server is running on port 8000 (`make run-backend` or `python manage.py runserver 8000`).
   - Check `frontend/.env` or confirm `VITE_API_URL` resolves to `http://localhost:8000/api`.
   - Verify Django CORS settings allow requests from `http://localhost:5173`.

2. **Model Training Timeouts**:
   - Training all models sequentially (`train-all`) takes ~90–180 seconds. Axios is configured with a 300,000ms (5-minute) timeout. If timeouts occur, verify GPU/CPU load on the host machine.

3. **Node Version Incompatibilities**:
   - React 19 and Vite 8 require Node.js 18+. If encountering runtime or build errors, run `nvm use 20` or install an updated Node.js release.
