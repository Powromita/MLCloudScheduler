# Model Directory — ML Pipeline

This directory contains the complete ML pipeline for multi-resource cloud
workload forecasting and adaptive scheduling.

## Module Index

| Module                    | Purpose                                                  |
| ------------------------- | -------------------------------------------------------- |
| `workload_generator.py`   | Bitbrains real-world workload loading                     |
| `lstm_model.py`           | Multi-resource LSTM forecaster (PyTorch)                  |
| `arima_model.py`          | Per-channel ARIMA forecaster (statsmodels)                |
| `combined_model.py`       | Adaptive LSTM+ARIMA ensemble with per-resource weights    |
| `anomaly_detector.py`     | Dual-strategy anomaly detection (Z-Score + Isolation Forest) |
| `predictive_scheduler.py` | ML-based predictive autoscaler                            |
| `reactive_scheduler.py`   | Threshold-based reactive autoscaler (baseline)            |
| `metrics_collector.py`    | Per-step simulation metrics recorder                      |
| `inference.py`            | Unified multi-model prediction interface                  |
| `evaluate.py`             | Scheduler comparison runner                               |
| `train_all.py`            | Master training pipeline (all 5 models)                   |
| `train_gbr.py`            | GBR training script                                       |
| `train_lstm.py`           | LSTM training script                                      |
| `train_arima.py`          | ARIMA training script                                     |

## Subdirectories

| Directory       | Contents                                                 |
| --------------- | -------------------------------------------------------- |
| `../models/` | Trained model artifacts (`.pkl`, `.pt`, `.json`)          |

## Quick Start

```bash
# Train all models (GBR → LSTM → ARIMA → Combined → AnomalyDetector)
python model/train_all.py
# or:
make train

# Train individual models
python model/train_gbr.py
python model/train_lstm.py
python model/train_arima.py

# Download real-world trace data
make download-data

# Run scheduler comparison
python model/evaluate.py
```

## Saved Model Artifacts

After training, the following files are written to the repository-level
`models/` directory:

| File                    | Model     | Description                              |
| ----------------------- | --------- | ---------------------------------------- |
| `gbr_model.pkl`         | GBR       | Trained MultiOutputRegressor             |
| `scaler.pkl`            | GBR       | MinMaxScaler fitted on training data      |
| `gbr_meta.json`         | GBR       | Architecture metadata                     |
| `lstm_model.pt`         | LSTM      | PyTorch state_dict                        |
| `lstm_scaler.pkl`       | LSTM      | MinMaxScaler for LSTM                     |
| `lstm_meta.json`        | LSTM      | Architecture metadata                     |
| `arima_meta.json`       | ARIMA     | Per-channel orders and feature count      |
| `arima_history.pkl`     | ARIMA     | Training history for prediction context   |
| `combined_meta.json`    | Combined  | Per-resource ensemble weights             |
| `anomaly_iforest.pkl`   | Anomaly   | Fitted Isolation Forest                   |
| `anomaly_meta.json`     | Anomaly   | Detector hyperparameters                  |
| `training_summary.json` | All       | Training metrics for all models           |

## Model Specifications

### Input / Output

All forecasting models use:
- **Window size**: 20 time steps
- **Forecast horizon**: 5 time steps
- **Features**: 4 (CPU usage, memory usage, network I/O, disk I/O)
- **Value range**: 0–100 (percentage utilisation)

### Inference API

```python
from model.inference import predict, predict_all

# Single model prediction
result = predict("lstm", window)  # window: shape (20, 4)
# Returns four five-step series: cpu, memory, network, and disk

# All models
results = predict_all(window)
# Returns: {"gbr": {...}, "lstm": {...}, "arima": {...}, "combined": {...}}
```

## Dependencies

- `numpy`, `pandas` — data manipulation
- `scikit-learn` — GBR, MinMaxScaler, Isolation Forest, metrics
- `torch` (PyTorch) — LSTM model
- `statsmodels` — ARIMA model
- `joblib` — model persistence
- `matplotlib`, `seaborn` — plotting (optional, set `MPLBACKEND=Agg`)
