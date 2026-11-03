# Frontend

React 19 + Vite + Chart.js. The API base URL comes from `VITE_API_URL`
(default `http://localhost:8000/api`).

```bash
cd frontend && npm install && npm run dev   # http://localhost:5173
npm test        # Vitest
npm run lint    # ESLint
npm run build   # production build in dist/
```

## Pages

| Route | Page | Shows |
|---|---|---|
| `/` | Overview | Research question; key findings from the latest experiment; model table with MAE, skill and CPU R²; pipeline. |
| `/model` | CNN-BiLSTM | The proposed model: architecture diagram, training curve (train/val loss, best epoch), ablation table and chart, "explain a forecast" (attention weights over the input window + P50/P90 forecast), design notes. |
| `/methodology` | Methodology | Data, leak-free split, models, schedulers, metrics, statistics, limitations. Split sizes come live from `/simulation/dataset-info/`. |
| `/results` | Results | The multi-VM study, read from `/ml/experiment-results/`. Forecast table (CI, skill, p), accuracy-vs-workload-level chart, P90 coverage, per-resource accuracy (table + bars), scheduling table per start-up delay and target (with unmet demand at equal cost), paired tests, figures, and a "re-run forecast validation" card (live multi-VM check). |
| `/report` | Report | One printable page: research question, method, forecast / per-resource / ablation / scheduling tables, figures, limitations. "Print / Save as PDF" uses the browser's print dialog; print CSS switches to black on white and hides the sidebar. |
| `/real-world` | Dataset | Split tiles, trace browser for VM 193 (steps + offset), tables of the training-pool and evaluation VMs. |
| `/training` | Model Training | Train one or all models as a background job (progress polled); test-period MAE, RMSE, skill and per-resource MAE; which model the scheduler uses. |
| `/comparison` | Model Comparison | Every model, baselines included, on one test slice; accuracy table; forecast-vs-actual chart with toggles and the CNN-BiLSTM P90 band; PNG export. |
| `/findings` | Scheduler Lab | Reactive vs predictive (vs oracle) on one test slice, with target, model and margin settings; demand-vs-capacity charts for all four resources. |
| `/what-if` | What-if Simulator | Pick a real test-period slice of any of the 31 VMs, or build a workload (scenario presets with base/peak per resource, or typed values) for CPU, memory, network and disk; the model forecasts it live and reactive, predictive and oracle schedulers run on it. Unmet demand per resource, capacity cost, and four demand/forecast/capacity charts. |
| `/metrics`, `/logs`, `/anomaly` | Logs (muted in the sidebar) | Debugging views: everything run from the dashboard, step by step. Not part of the presentation. |

Sidebar order: **Research** (Overview, Methodology, CNN-BiLSTM, Results, Report) ·
**Data & Models** (Dataset, Model Training, Model Comparison) · **Experiments**
(Scheduler Lab, What-if Simulator) · **Logs** (Metrics, Run Logs, Anomaly Log).

## Shared code

| File | Contents |
|---|---|
| `src/constants/modelConfig.js` | Model labels and roles (proposed / baseline / naive / experimental), chart colours, `schedulerLabel()`, formatting helpers, `deltaClass()`, chart-data helpers (`bestEpoch`, `skillVsLoadPoints`, `ablationRows`, `perResourceRows`, `explainSeries`). |
| `src/components/Sidebar.jsx` | Navigation groups and the backend health dot (`/api/health/`). |
| `src/components/ui.jsx` | `StatBox`, `PageHeader`, `Callout`, `Empty`, `Loading`, `RoleBadge`. |
| `src/charts/ForecastChart.jsx` | Actual vs forecasts, with the CNN-BiLSTM P90 band when available. |
| `src/charts/ArchitectureDiagram.jsx` | Inline-SVG diagram of the CNN-BiLSTM pipeline. |
| `src/charts/TrainingCurveChart.jsx` | Train/validation loss per epoch with the best epoch marked. |
| `src/charts/SkillVsLoadChart.jsx` | Per-VM skill vs mean CPU load (Results page). |
| `src/charts/ExplainChart.jsx` | CPU history with attention bars and the P50/P90 forecast. |
| `src/components/PerResourceAccuracy.jsx` | MAE per resource per model (Results, Report). |
| `src/components/ValidationCard.jsx` | Re-run the multi-VM forecast validation (Results). |
| `src/components/ExplainPanel.jsx` | "Explain a forecast" panel (CNN-BiLSTM page). |
| `src/charts/ComparisonChart.jsx` | `DemandCapacityChart`: demand vs each scheduler's capacity. |
| `src/charts/WorkloadChart.jsx` | Four-resource trace. |
| `src/services/api.js` | One function per endpoint, plus `runJob()` to start a background job and poll it. |
| `src/__tests__/` | Vitest tests for the chart/data helpers and the API client. |

Models are shown with a role badge: **proposed** (CNN-BiLSTM), **baseline**
(NLinear, GBR, ARIMA), **naive** (persistence, moving average) and
**experimental** (the adaptive CNN-BiLSTM + GBR ensemble; internal role key
`ensemble`).

Removed components (radar chart with a made-up axis, unused pages, charts and
assets) are in `archive/frontend/`.
