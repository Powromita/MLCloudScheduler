"""
model/lstm_model.py
--------------------
CNN + Bidirectional LSTM + Temporal Self-Attention forecaster for multi-resource
cloud workload prediction across four signals: CPU, memory, network I/O, and disk I/O.

Architecture
------------
Input (window=40, raw_features=4)
  → Feature engineering (log1p · lags t-1..t-5 · rolling mean/std, window=5)
  → StandardScaler
  → Conv1D(64, kernel=3, ReLU) + MaxPool1D(2)
  → BiLSTM(64, return_sequences=True) + Dropout(0.2)
  → BiLSTM(32)
  → Temporal Self-Attention
  → Dense(32, ReLU) + Dense(horizon × n_out_features)
  → Reshape(horizon, n_out_features)

The model consumes a 40-step window of (cpu, memory, network, disk) signals and
produces a 5-step-ahead forecast for all four resource dimensions, enabling
proactive multi-resource autoscaling scheduling.

Feature Engineering
-------------------
For each of 4 input channels:
  - Log1p transform for variance stabilisation (heavy-tailed metrics)
  - 5 lag features (t-1 … t-5)
  - Rolling mean and std (window=5)
Total derived features per step = 4 × (1 + 5 + 2) = 32

Usage (standalone):
    python model/lstm_model.py

Outputs:
    models/lstm_model.pt      (state_dict)
    models/lstm_scaler.pkl    (StandardScaler fitted on engineered features)
    models/lstm_meta.json    (architecture + feature metadata)
"""

import os
import sys
import json
import warnings

import numpy as np
import joblib

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# ── Hyperparameters ───────────────────────────────────────────────────────────
WINDOW_SIZE      = 40     # input sequence length (steps)
FORECAST_HORIZON = 5      # output horizon (steps)
N_FEATURES       = 4      # raw input channels: cpu, memory, network, disk
N_LAG            = 5      # number of lag features per channel
ROLL_WIN         = 5      # rolling statistics window
HIDDEN_SIZE      = 64     # BiLSTM units per direction
NUM_LAYERS       = 2      # number of BiLSTM layers
EPOCHS           = 150
LR               = 0.001
BATCH_SIZE       = 64
MODEL_DIR        = os.path.join(os.path.dirname(os.path.dirname(__file__)), "models")

# Derived: feature dimension after engineering
# 4 channels × (1 raw + 5 lags + 2 rolling) = 32
N_ENG_FEATURES   = N_FEATURES * (1 + N_LAG + 2)


# ── PyTorch lazy import ───────────────────────────────────────────────────────
def _get_torch():
    import torch
    import torch.nn as nn
    return torch, nn


# ── Feature engineering ───────────────────────────────────────────────────────
def engineer_features(data: np.ndarray, n_lag: int = N_LAG,
                      roll_win: int = ROLL_WIN) -> np.ndarray:
    """
    Apply log1p transform, lag features, and rolling statistics to a
    multivariate time series.

    Parameters
    ----------
    data : np.ndarray
        Shape (n_steps, n_channels).  Values on [0, 100] scale.
    n_lag : int
        Number of lag steps to create per channel.
    roll_win : int
        Window size for rolling mean and std.

    Returns
    -------
    np.ndarray
        Engineered feature matrix of shape
        (n_steps - n_lag - roll_win + 1, n_channels × (1 + n_lag + 2)).
        Leading rows that contain NaN from lagging are dropped.
    """
    import pandas as pd

    n_steps, n_ch = data.shape

    # Log1p on raw values (stabilise heavy-tailed CPU/memory/network)
    log_data = np.log1p(data)

    df = pd.DataFrame(log_data, columns=[f"ch{i}" for i in range(n_ch)])

    # Add lag features for each channel
    for ch in range(n_ch):
        col = f"ch{ch}"
        for lag in range(1, n_lag + 1):
            df[f"{col}_lag{lag}"] = df[col].shift(lag)

    # Add rolling mean and std for each channel
    for ch in range(n_ch):
        col = f"ch{ch}"
        df[f"{col}_roll_mean"] = df[col].rolling(roll_win).mean()
        df[f"{col}_roll_std"]  = df[col].rolling(roll_win).std().fillna(0.0)

    df.dropna(inplace=True)
    return df.values.astype(np.float32)


# ── PyTorch model components ──────────────────────────────────────────────────
def _build_net(n_eng_features: int, hidden: int, n_out: int, horizon: int,
               torch_module):
    """Construct the CNN + BiLSTM + Attention network as a nn.Module."""
    torch, nn = _get_torch()

    class TemporalAttention(nn.Module):
        """Additive (Bahdanau-style) temporal self-attention over LSTM outputs."""
        def __init__(self, d_model: int):
            super().__init__()
            self.W = nn.Linear(d_model, d_model, bias=False)
            self.v = nn.Linear(d_model, 1, bias=False)

        def forward(self, x):
            # x: (B, T, d_model)
            scores = self.v(torch.tanh(self.W(x)))   # (B, T, 1)
            weights = torch.softmax(scores, dim=1)    # (B, T, 1)
            context = (weights * x).sum(dim=1)        # (B, d_model)
            return context

    class _Net(nn.Module):
        """
        CNN + BiLSTM + Temporal Attention multi-step forecaster.

        Architecture:
          Conv1D(64, 3, ReLU) → MaxPool1D(2)
          → BiLSTM(64, return_sequences) + Dropout(0.2)
          → BiLSTM(32, return_sequences)
          → TemporalAttention
          → Dense(32, ReLU) → Dense(horizon × n_out_features)
          → Reshape(horizon, n_out_features)
        """
        def __init__(self, n_eng_features, hidden, n_out, horizon):
            super().__init__()
            self.horizon  = horizon
            self.n_out    = n_out

            # CNN feature extractor
            self.conv1 = nn.Conv1d(n_eng_features, 64, kernel_size=3, padding=1)
            self.pool  = nn.MaxPool1d(kernel_size=2)

            # Bidirectional LSTM layers
            self.bilstm1 = nn.LSTM(
                input_size=64, hidden_size=hidden,
                num_layers=1, batch_first=True, bidirectional=True,
            )
            self.drop1 = nn.Dropout(0.2)
            self.bilstm2 = nn.LSTM(
                input_size=hidden * 2, hidden_size=hidden // 2,
                num_layers=1, batch_first=True, bidirectional=True,
            )

            # Attention over BiLSTM2 outputs (d_model = hidden)
            self.attention = TemporalAttention(d_model=hidden)

            # Output head
            self.fc1 = nn.Linear(hidden, 32)
            self.relu = nn.ReLU()
            self.fc2  = nn.Linear(32, horizon * n_out)

        def forward(self, x):
            # x: (B, T, n_eng_features)
            # Conv1D expects (B, C, L)
            xc = x.permute(0, 2, 1)                  # (B, n_eng_features, T)
            xc = torch.relu(self.conv1(xc))           # (B, 64, T)
            xc = self.pool(xc)                        # (B, 64, T//2)
            xc = xc.permute(0, 2, 1)                  # (B, T//2, 64)

            # BiLSTM layers
            out1, _ = self.bilstm1(xc)                # (B, T//2, hidden*2)
            out1 = self.drop1(out1)
            out2, _ = self.bilstm2(out1)              # (B, T//2, hidden)

            # Temporal attention → context vector
            ctx = self.attention(out2)                # (B, hidden)

            # Decode
            out = self.relu(self.fc1(ctx))            # (B, 32)
            out = self.fc2(out)                       # (B, horizon * n_out)
            return out                                # reshape done in LSTMForecaster

    return _Net(n_eng_features, hidden, n_out, horizon)


# ── LSTMForecaster ────────────────────────────────────────────────────────────
class LSTMForecaster:
    """
    CNN + Bidirectional LSTM + Temporal Attention multi-resource forecaster.

    External API is identical to the previous unidirectional LSTM:
      fit(data)   → dict of metrics
      predict(window) → np.ndarray shape (forecast_horizon, n_features)
      save() / load()

    Internally the model applies feature engineering (log1p + lags +
    rolling stats) before training and inference, so the     raw (N, 4) array
    is sufficient as input.
    """

    def __init__(self, window: int = WINDOW_SIZE, hidden: int = HIDDEN_SIZE,
                 n_features: int = N_FEATURES,
                 forecast_horizon: int = FORECAST_HORIZON):
        self.window           = window
        self.hidden           = hidden
        self.n_features       = n_features     # raw output channels (3)
        self.forecast_horizon = forecast_horizon
        self._n_lag           = N_LAG
        self._roll_win        = ROLL_WIN
        # Computed after feature engineering
        self._n_eng           = n_features * (1 + N_LAG + 2)
        self._model           = None
        self._scaler          = None
        self._ready           = False

    # kept for test backward-compat
    @property
    def layers(self):
        return NUM_LAYERS

    # ── internal helpers ──────────────────────────────────────────────────────
    def _build_model(self):
        torch, nn = _get_torch()
        return _build_net(self._n_eng, self.hidden, self.n_features,
                          self.forecast_horizon, nn)

    def _engineer(self, data: np.ndarray) -> np.ndarray:
        """Apply feature engineering; returns (n_valid_steps, n_eng_features)."""
        return engineer_features(data, n_lag=self._n_lag, roll_win=self._roll_win)

    def _build_dataset(self, eng_data: np.ndarray, target_data: np.ndarray):
        """
        Build sliding-window (X, y) pairs.

        Parameters
        ----------
        eng_data : np.ndarray
            Engineered + scaled features, shape (n_valid, n_eng_features).
        target_data : np.ndarray
            Original data aligned to eng_data rows, shape (n_valid, n_out).

        Returns
        -------
        X : (n_samples, window, n_eng_features)
        y : (n_samples, horizon * n_out)
        """
        X, y = [], []
        step = self.window + self.forecast_horizon
        for i in range(len(eng_data) - step + 1):
            X.append(eng_data[i: i + self.window])
            target = target_data[i + self.window: i + self.window + self.forecast_horizon]
            y.append(target.flatten())
        return np.array(X, dtype=np.float32), np.array(y, dtype=np.float32)

    # ── training ──────────────────────────────────────────────────────────────
    def fit(self, data: np.ndarray, verbose: bool = True) -> dict:
        """
        Train the CNN + BiLSTM + Attention model on multivariate workload data.

        Parameters
        ----------
        data : np.ndarray
            Shape (n_timesteps, n_features) — raw resource utilisation values
            in the [0, 100] range.  1-D input is supported for backward compat.

        Returns
        -------
        dict
            Per-resource and overall metrics: cpu_r2, memory_r2, network_r2,
            cpu_rmse, cpu_mae, rmse, mae, r2.
        """
        torch, nn = _get_torch()
        from sklearn.preprocessing import StandardScaler
        from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score

        # Backward compat: single-signal input
        if data.ndim == 1:
            data = data.reshape(-1, 1)
            data = np.column_stack([data, data * 0.7, data * 0.5])
            self.n_features = 3

        # Feature engineering (returns shorter array due to lag/rolling NaN drop)
        eng = self._engineer(data)
        # Align original data to engineered rows
        # engineer_features drops (n_lag + roll_win - 1) leading rows
        n_dropped = len(data) - len(eng)
        raw_aligned = data[n_dropped:]

        # Scale engineered features
        self._scaler = StandardScaler()
        eng_scaled = self._scaler.fit_transform(eng)

        # Scale target (raw channels) with a separate MinMaxScaler for inverse transform
        from sklearn.preprocessing import MinMaxScaler
        self._target_scaler = MinMaxScaler()
        target_scaled = self._target_scaler.fit_transform(raw_aligned)

        # Update n_eng in case n_features changed
        self._n_eng = self.n_features * (1 + self._n_lag + 2)

        X, y = self._build_dataset(eng_scaled, target_scaled)
        split = int(0.85 * len(X))
        X_tr, X_te = X[:split], X[split:]
        y_tr, y_te = y[:split], y[split:]

        X_tr_t = torch.tensor(X_tr)
        y_tr_t = torch.tensor(y_tr)
        X_te_t = torch.tensor(X_te)

        model     = self._build_model()
        optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=30, T_mult=2
        )
        criterion = nn.HuberLoss()

        best_loss, best_state, patience = float("inf"), None, 0

        for epoch in range(EPOCHS):
            model.train()
            perm = torch.randperm(len(X_tr_t))
            epoch_loss, n_batches = 0.0, 0
            for start in range(0, len(X_tr_t), BATCH_SIZE):
                idx = perm[start: start + BATCH_SIZE]
                xb, yb = X_tr_t[idx], y_tr_t[idx]
                optimizer.zero_grad()
                loss = criterion(model(xb), yb)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                epoch_loss += loss.item()
                n_batches  += 1
            epoch_loss /= max(1, n_batches)
            scheduler.step(epoch)

            if epoch_loss < best_loss:
                best_loss  = epoch_loss
                best_state = {k: v.clone() for k, v in model.state_dict().items()}
                patience   = 0
            else:
                patience += 1

            if patience > 30:
                if verbose:
                    print(f"  BiLSTM Early stop at epoch {epoch + 1}")
                break

            if verbose and (epoch + 1) % 25 == 0:
                print(f"  BiLSTM Epoch {epoch+1}/{EPOCHS}  "
                      f"loss={epoch_loss:.6f}  best={best_loss:.6f}")

        model.load_state_dict(best_state)
        self._model = model
        self._ready = True

        # ── Evaluate on test set ──────────────────────────────────────────────
        model.eval()
        with torch.no_grad():
            y_pred_s = model(X_te_t).numpy()

        y_pred_s = y_pred_s.reshape(-1, self.forecast_horizon, self.n_features)
        y_te_r   = y_te.reshape(-1, self.forecast_horizon, self.n_features)

        resource_names = ["cpu", "memory", "network", "disk"]
        metrics = {}
        all_pred, all_true = [], []

        for f_idx in range(self.n_features):
            pred_col = y_pred_s[:, :, f_idx].flatten().reshape(-1, 1)
            true_col = y_te_r[:, :, f_idx].flatten().reshape(-1, 1)

            # Build n_features-wide dummy arrays for inverse_transform
            pred_full = np.zeros((len(pred_col), self.n_features))
            true_full = np.zeros((len(true_col), self.n_features))
            pred_full[:, f_idx] = pred_col.flatten()
            true_full[:, f_idx] = true_col.flatten()
            pred_inv = self._target_scaler.inverse_transform(pred_full)[:, f_idx]
            true_inv = self._target_scaler.inverse_transform(true_full)[:, f_idx]

            rmse = float(np.sqrt(mean_squared_error(true_inv, pred_inv)))
            mae  = float(mean_absolute_error(true_inv, pred_inv))
            r2   = float(r2_score(true_inv, pred_inv))

            name = resource_names[f_idx] if f_idx < len(resource_names) else f"feat{f_idx}"
            metrics[f"{name}_rmse"] = rmse
            metrics[f"{name}_mae"]  = mae
            metrics[f"{name}_r2"]   = r2

            all_pred.extend(pred_inv.tolist())
            all_true.extend(true_inv.tolist())

        metrics["rmse"] = float(np.sqrt(mean_squared_error(all_true, all_pred)))
        metrics["mae"]  = float(mean_absolute_error(all_true, all_pred))
        metrics["r2"]   = float(r2_score(all_true, all_pred))

        return metrics

    # ── inference ─────────────────────────────────────────────────────────────
    def predict(self, window: np.ndarray) -> np.ndarray:
        """
        Forecast the next ``forecast_horizon`` steps for all resources.

        Parameters
        ----------
        window : np.ndarray
            Shape (window_size, n_features) or greater — last observations.
            Also accepts a 1-D array by deriving the remaining resource
            channels using the same compatibility convention as inference.

        Returns
        -------
        np.ndarray
            Shape (forecast_horizon, n_features).
        """
        if not self._ready:
            raise RuntimeError("Model not trained. Call fit() or load() first.")
        torch, _ = _get_torch()

        if isinstance(window, list):
            window = np.array(window, dtype=np.float32)
        if window.ndim == 1:
            w = window[-self.window:]
            window = np.column_stack([w, w * 0.7, w * 0.5, w * 0.4])

        # Need enough history for feature engineering + window
        min_needed = self.window + self._n_lag + self._roll_win - 1
        if len(window) < min_needed:
            # Pad by repeating the first row
            pad = np.tile(window[0], (min_needed - len(window), 1))
            window = np.vstack([pad, window])

        # Engineer features on the full available history
        eng = self._engineer(window)
        # Take the last `window` rows for the sequence
        eng_win = eng[-self.window:]
        eng_scaled = self._scaler.transform(eng_win)

        x = torch.tensor(eng_scaled[None], dtype=torch.float32)  # (1, T, F)
        self._model.eval()
        with torch.no_grad():
            pred_s = self._model(x).numpy().flatten()

        pred_s = pred_s.reshape(self.forecast_horizon, self.n_features)
        pred   = self._target_scaler.inverse_transform(pred_s)
        return pred

    # ── persistence ───────────────────────────────────────────────────────────
    def save(self, directory: str | None = None):
        torch, _ = _get_torch()
        d = directory or MODEL_DIR
        os.makedirs(d, exist_ok=True)
        torch.save(self._model.state_dict(), os.path.join(d, "lstm_model.pt"))
        joblib.dump(self._scaler, os.path.join(d, "lstm_scaler.pkl"))
        joblib.dump(self._target_scaler, os.path.join(d, "lstm_target_scaler.pkl"))
        meta = {
            "architecture":     "CNN+BiLSTM+Attention",
            "hidden_size":      self.hidden,
            "window_size":      self.window,
            "n_features":       self.n_features,
            "forecast_horizon": self.forecast_horizon,
            "n_lag":            self._n_lag,
            "roll_win":         self._roll_win,
            "n_eng_features":   self._n_eng,
        }
        with open(os.path.join(d, "lstm_meta.json"), "w") as f:
            json.dump(meta, f, indent=2)

    def load(self, directory: str | None = None) -> bool:
        torch, _ = _get_torch()
        d = directory or MODEL_DIR
        meta_path   = os.path.join(d, "lstm_meta.json")
        model_path  = os.path.join(d, "lstm_model.pt")
        sc_path     = os.path.join(d, "lstm_scaler.pkl")
        tsc_path    = os.path.join(d, "lstm_target_scaler.pkl")

        if not all(os.path.exists(p) for p in [model_path, sc_path]):
            return False

        if os.path.exists(meta_path):
            with open(meta_path) as f:
                meta = json.load(f)
            self.window           = meta.get("window_size", WINDOW_SIZE)
            self.hidden           = meta.get("hidden_size", HIDDEN_SIZE)
            self.n_features       = meta.get("n_features", N_FEATURES)
            self.forecast_horizon = meta.get("forecast_horizon", FORECAST_HORIZON)
            self._n_lag           = meta.get("n_lag", N_LAG)
            self._roll_win        = meta.get("roll_win", ROLL_WIN)
            self._n_eng           = meta.get("n_eng_features",
                                             self.n_features * (1 + N_LAG + 2))

        self._model = self._build_model()
        self._model.load_state_dict(
            torch.load(model_path, map_location="cpu", weights_only=True)
        )
        self._model.eval()
        self._scaler = joblib.load(sc_path)

        if os.path.exists(tsc_path):
            self._target_scaler = joblib.load(tsc_path)
        else:
            # Backward compat: old saves only have lstm_scaler.pkl (MinMaxScaler)
            from sklearn.preprocessing import MinMaxScaler
            warnings.warn(
                "lstm_target_scaler.pkl not found; using identity target scaler. "
                "Retrain the model for accurate inverse transforms.",
                RuntimeWarning,
            )
            self._target_scaler = MinMaxScaler()
            # Fit with identity mapping so inverse_transform is a no-op
            dummy = np.zeros((2, self.n_features))
            dummy[1] = 1.0
            self._target_scaler.fit(dummy)

        self._ready = True
        return True

    def is_ready(self) -> bool:
        return self._ready


# ── Singleton for backend ─────────────────────────────────────────────────────
_lstm_instance: LSTMForecaster | None = None


def get_lstm() -> LSTMForecaster:
    global _lstm_instance
    if _lstm_instance is None:
        _lstm_instance = LSTMForecaster()
        _lstm_instance.load()
    return _lstm_instance
