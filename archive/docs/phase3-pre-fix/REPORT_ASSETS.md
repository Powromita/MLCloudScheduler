# Report and Presentation Assets

This document lists the graphs, tables, downloadable files, and UI outputs that can be used directly in a report or slide deck.

## 1. Core Visuals by Page

### Dashboard
- Model status cards with `R²`, `Accuracy`, `RMSE`, and `MAE`.
- Model Accuracy Summary table for all four models.
- Scheduler comparison summary cards for reactive vs predictive runs.

### Simulation
- `WorkloadChart` time-series for CPU, Memory, Network I/O, and Disk I/O.
- Live Mode animation that reveals the selected workload step-by-step.
- Real-trace preview for Bitbrains selections via `/api/simulation/trace-preview/`.

### Real World Dataset
- `WorkloadChart` for extracted Bitbrains trace windows.
- Dataset metadata cards and dataset list/history.

### Training
- Model training cards with live metrics and per-resource breakdowns.
- Training history table including `Accuracy`.

### Findings
- Scheduler comparison summary cards.
- `WorkloadComparisonChart` overlay of actual workload vs reactive/predictive capacity.
- Per-resource overload grouped bar chart.
- Model Accuracy tab with per-model `R²`, `Accuracy`, `RMSE`, `MAE`.
- Saved run history tables for scheduler comparisons and model accuracy runs.

### Model Comparison
- `ForecastChart` showing actual workload vs GBR/LSTM/ARIMA/Combined predictions.
- `RadarChart` with `R²`, `Accuracy`, `RMSE Accuracy`, `MAE Accuracy`, and fit quality.
- `BarCompareChart` panels comparing model metrics.
- Comparison history table with `*_accuracy` fields.

### Comparison
- `BarCompareChart` for overload/capacity/cost comparisons.
- `CpuComparisonChart` for CPU utilisation traces.
- `CapacityComparisonChart` for allocated resource capacity.

### Statistical Validation
- Bar chart of mean `R² ± std` across multiple runs.
- Pairwise comparison cards for LSTM vs GBR/ARIMA/Combined.
- Detailed validation table.

### Logs and Anomaly
- Scheduler run detail tables and per-step action logs.
- Anomaly summary cards and anomaly log tables.

## 2. Downloadable Files and Export Actions

### PNG Exports
- `overload-comparison.png` — exported from Findings page (per-resource overload chart).
- `forecast-comparison.png` — exported from Findings page (forecast vs actual chart).

### CSV Exports
- `statistical_validation_results.csv` — exported from Statistical Validation page.

### Browser-local run history
- `model_accuracy_history` — localStorage key storing model comparison results for quick viewing in the UI.
- `scheduler_comparison_history` — localStorage key storing scheduler comparison history.

## 3. Where to Capture Screenshots for a Report

- Dashboard: overview of model readiness and global summaries.
- Metrics: aggregated run statistics and the model accuracy summary.
- Simulation: workload generation and real-trace preview.
- Findings: both scheduler comparison and model accuracy tabs.
- Model Comparison: forecast chart, radar chart, and metrics table.
- Statistical Validation: bar chart and pairwise comparison cards.

## 4. Notes for Report Writing

- Use `Accuracy` together with `R²`, `RMSE`, and `MAE` when comparing models.
- If the model comparison page is run from a selected dataset, the comparison uses that dataset’s `pattern`, `steps`, and `seed`.
- The backend persists comparison metrics, including accuracy, so figures can be reproduced from stored results.
