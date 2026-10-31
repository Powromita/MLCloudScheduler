# Frontend — React + Vite Dashboard

Interactive research dashboard for the ML-Based Adaptive Cloud Resource
Scheduling project.

## Tech Stack

| Package             | Version   | Purpose                    |
| ------------------- | --------- | -------------------------- |
| React               | 19.2.5    | UI framework                |
| Vite                | 8.0.9     | Build tool & dev server     |
| react-router-dom    | 7.14.1    | Client-side routing         |
| axios               | 1.15.1    | HTTP client                 |
| chart.js            | 4.5.1     | Chart rendering             |
| react-chartjs-2     | 5.3.1     | React chart wrapper         |
| lucide-react        | 1.8.0     | Icon library                |
| react-hot-toast     | 2.6.0     | Toast notifications         |

## Development

```bash
# Install dependencies (via Makefile with nvm)
make frontend

# Or directly:
cd frontend && npm install && npm run dev
```

| Command         | Description                    |
| --------------- | ------------------------------ |
| `npm run dev`   | Start Vite dev server (:5173)  |
| `npm run build` | Production build               |
| `npm run lint`  | Run ESLint                     |
| `npm run preview` | Preview production build     |

## Configuration

Set `VITE_API_URL` to override the backend URL (default: `http://localhost:8000/api`).

## Page Routes

| Route                      | Page                      | Description                    |
| -------------------------- | ------------------------- | ------------------------------ |
| `/`                        | DashboardPage             | Project overview dashboard      |
| `/simulation`              | SimulationPage            | Workload generation & viz       |
| `/real-world`              | RealWorldDatasetPage      | Bitbrains GWA-T-12 trace viewer |
| `/training`                | TrainingPage              | Model training controls         |
| `/findings`                | FindingsPage              | Research analysis               |
| `/comparison`              | ModelComparisonPage       | Model performance comparison    |
| `/statistical-validation`  | StatisticalValidationPage | Statistical validation          |
| `/metrics`                 | MetricsPage               | Detailed metrics                |
| `/logs`                    | LogsPage                  | Run history logs                |
| `/anomaly`                 | AnomalyLogPage            | Anomaly detection log           |

See [docs/frontend.md](../docs/frontend.md) for detailed documentation.

## Phase 3 evaluation

The dashboard presents the Bitbrains four-resource model configuration:
CPU, memory, network I/O, and disk I/O. Offline evaluation is run from the
repository root:

```bash
source .venv/bin/activate
python scripts/evaluate_phase3.py
```

The evaluator compares persistence, moving-average, GBR, LSTM, ARIMA, and
Combined forecasts and reports MAE, RMSE, R², and P95 absolute error per
resource and forecast horizon 1–5. Detailed results are written to
`outputs/phase3/`.
