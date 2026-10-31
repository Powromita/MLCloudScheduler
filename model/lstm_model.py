"""
model/lstm_model.py
--------------------
CNN-BiLSTM with temporal attention — the project's proposed forecaster for
the four Bitbrains signals (CPU, memory, network I/O, disk I/O).

Pipeline for one forecast made after observing step t-1
-------------------------------------------------------
history (last 45 steps × 4)
  → per-window normalisation (RevIN): subtract the window mean, divide by the
    window std (floored at 1 point) — the model sees the *shape* of recent
    load, not its absolute level, so it transfers between busy and quiet VMs
  → features per step and resource: value, lags 1–5, rolling mean/std (5)
    = 32 features × 40 steps
  → Conv1D(64, k=3) + MaxPool(2)          local patterns
  → BiLSTM(64) → Dropout(0.2) → BiLSTM(32)  temporal dynamics
  → additive temporal attention            which past steps matter
  → Dense(32) → two heads: P50 and P90 of the change over the next 5 steps
  → de-normalise and add to the last value

Training
--------
* Target: change from the last value (forecast = last + change).
* Loss: pinball (quantile) loss for P50 and P90; P90 = P50 + softplus(·) so it
  can never fall below P50.
* Data: the training segments of one or many VMs; early stopping on the
  validation segments.
* Ablation switches: revin, use_cnn, use_attention, use_features.
"""

from __future__ import annotations

import json
import os
import time
import warnings

import joblib
import numpy as np

from model.config import FORECAST_HORIZON, MODEL_DIR, N_FEATURES

# ── Hyperparameters ───────────────────────────────────────────────────────────
WINDOW_SIZE = 40
N_LAG = 5
ROLL_WIN = 5
HIDDEN_SIZE = 64
DROPOUT = 0.2
EPOCHS = 60
PATIENCE = 8
LR = 0.001
BATCH_SIZE = 256
SEED = 42
SIGMA_FLOOR = 1.0          # percentage points; avoids dividing by ~0 on flat signals
QUANTILES = (0.5, 0.9)
MAX_TRAIN_WINDOWS = 120_000   # random subsample of training windows (keeps CPU training time sensible)
N_SEEDS = 3                # ensemble members trained with different seeds, outputs averaged

N_ENG_FEATURES = N_FEATURES * (1 + N_LAG + 2)


def _get_torch():
    import torch
    import torch.nn as nn
    return torch, nn


def device():
    """CUDA GPU when available (override with ML_DEVICE=cpu), else CPU."""
    torch, _ = _get_torch()
    want = os.environ.get("ML_DEVICE", "auto").lower()
    if want != "cpu" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


# ── Feature engineering ───────────────────────────────────────────────────────
def engineer_features(data: np.ndarray, n_lag: int = N_LAG,
                      roll_win: int = ROLL_WIN) -> np.ndarray:
    """log1p + lags + rolling mean/std for a single series (kept for reference/tests).

    Causal: the value at row i only depends on rows <= i. Leading rows without
    enough history are dropped.
    """
    blocks = np.log1p(np.clip(np.asarray(data, dtype=float), 0, None))[None]
    return _block_features(blocks, n_lag, roll_win)[0]


def _block_features(blocks: np.ndarray, n_lag: int = N_LAG, roll_win: int = ROLL_WIN,
                    use_features: bool = True) -> np.ndarray:
    """Vectorised features for a batch of blocks (n, L, F) → (n, L - nd, F_out)."""
    nd = max(n_lag, roll_win - 1)
    L = blocks.shape[1]
    cur = blocks[:, nd:]
    if not use_features:
        return cur.astype(np.float32)
    F = blocks.shape[2]
    lags = [blocks[:, nd - lag:L - lag] for lag in range(1, n_lag + 1)]
    win = np.lib.stride_tricks.sliding_window_view(blocks, roll_win, axis=1)  # (n, L-rw+1, F, rw)
    win = win[:, nd - (roll_win - 1):]
    r_mean, r_std = win.mean(axis=-1), win.std(axis=-1, ddof=1)
    # Column order: values of all channels, then each channel's lags 1..N,
    # then each channel's (rolling mean, rolling std).
    parts = [cur]
    for ch in range(F):
        parts.extend(lag[:, :, ch:ch + 1] for lag in lags)
    for ch in range(F):
        parts.extend([r_mean[:, :, ch:ch + 1], r_std[:, :, ch:ch + 1]])
    return np.concatenate(parts, axis=-1).astype(np.float32)


# ── Network ───────────────────────────────────────────────────────────────────
def _build_net(n_in: int, hidden: int, n_out: int, horizon: int, n_quantiles: int,
               use_cnn: bool = True, use_attention: bool = True):
    torch, nn = _get_torch()

    class TemporalAttention(nn.Module):
        def __init__(self, d_model: int):
            super().__init__()
            self.W = nn.Linear(d_model, d_model, bias=False)
            self.v = nn.Linear(d_model, 1, bias=False)

        def forward(self, x):
            weights = torch.softmax(self.v(torch.tanh(self.W(x))), dim=1)
            self.last_weights = weights.detach()      # (B, T, 1), kept for explain()
            return (weights * x).sum(dim=1)

    class _Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.use_cnn, self.use_attention = use_cnn, use_attention
            self.n_out, self.horizon, self.nq = n_out, horizon, n_quantiles
            if use_cnn:
                self.conv1 = nn.Conv1d(n_in, 64, kernel_size=3, padding=1)
                self.pool = nn.MaxPool1d(kernel_size=2)
            else:
                self.proj = nn.Linear(n_in, 64)
            self.bilstm1 = nn.LSTM(64, hidden, batch_first=True, bidirectional=True)
            self.drop1 = nn.Dropout(DROPOUT)
            self.bilstm2 = nn.LSTM(hidden * 2, hidden // 2, batch_first=True, bidirectional=True)
            if use_attention:
                self.attention = TemporalAttention(d_model=hidden)
            self.fc1 = nn.Linear(hidden, 32)
            self.relu = nn.ReLU()
            self.fc2 = nn.Linear(32, horizon * n_out * n_quantiles)

        def forward(self, x):
            if self.use_cnn:
                xc = torch.relu(self.conv1(x.permute(0, 2, 1)))
                xc = self.pool(xc).permute(0, 2, 1)
            else:
                xc = torch.relu(self.proj(x))
            out1, _ = self.bilstm1(xc)
            out2, _ = self.bilstm2(self.drop1(out1))
            ctx = self.attention(out2) if self.use_attention else out2[:, -1]
            raw = self.fc2(self.relu(self.fc1(ctx))).view(-1, self.nq, self.horizon * self.n_out)
            # Quantile 0 is the median; higher quantiles = median + positive offsets.
            outs = [raw[:, 0]]
            for q in range(1, self.nq):
                outs.append(outs[-1] + torch.nn.functional.softplus(raw[:, q]))
            return torch.stack(outs, dim=1)          # (B, Q, H*F)

    return _Net()


def _pinball(pred, target, quantiles):
    """pred (B, Q, D), target (B, D)."""
    torch, _ = _get_torch()
    losses = []
    for i, q in enumerate(quantiles):
        e = target - pred[:, i]
        losses.append(torch.maximum(q * e, (q - 1) * e).mean())
    return sum(losses) / len(losses)


# ── Forecaster ────────────────────────────────────────────────────────────────
class LSTMForecaster:
    name = "lstm"

    def __init__(self, window: int = WINDOW_SIZE, hidden: int = HIDDEN_SIZE,
                 n_features: int = N_FEATURES, forecast_horizon: int = FORECAST_HORIZON,
                 revin: bool = True, quantiles=QUANTILES, use_cnn: bool = True,
                 use_attention: bool = True, use_features: bool = True,
                 n_seeds: int = N_SEEDS):
        self.window = window
        self.hidden = hidden
        self.n_features = n_features
        self.forecast_horizon = forecast_horizon
        self.revin = revin
        self.quantiles = tuple(quantiles)
        self.use_cnn = use_cnn
        self.use_attention = use_attention
        self.use_features = use_features
        self.n_seeds = n_seeds
        self._members: list = []     # trained networks (one per seed)
        self._n_lag = N_LAG
        self._roll_win = ROLL_WIN
        self._model = None
        self._scaler = None          # StandardScaler on features
        self._target_scaler = None   # StandardScaler on (normalised) changes
        self._ready = False
        self.training_info: dict = {}

    # ── shape helpers ────────────────────────────────────────────────────────
    @property
    def n_dropped(self) -> int:
        return max(self._n_lag, self._roll_win - 1)

    @property
    def min_history(self) -> int:
        return self.window + self.n_dropped

    @property
    def _n_in(self) -> int:
        return self.n_features * (1 + self._n_lag + 2) if self.use_features else self.n_features

    def config(self) -> dict:
        return {"window": self.window, "hidden": self.hidden, "revin": self.revin,
                "quantiles": list(self.quantiles), "use_cnn": self.use_cnn,
                "use_attention": self.use_attention, "use_features": self.use_features,
                "n_seeds": self.n_seeds}

    def _build_model(self):
        return _build_net(self._n_in, self.hidden, self.n_features, self.forecast_horizon,
                          len(self.quantiles), self.use_cnn, self.use_attention)

    # ── windows ──────────────────────────────────────────────────────────────
    def _blocks(self, data: np.ndarray, origins) -> np.ndarray:
        L = self.min_history
        idx = np.asarray(origins)[:, None] + np.arange(-L, 0)[None, :]
        return np.asarray(data, dtype=np.float32)[idx]          # (n, L, F)

    def _normalise(self, blocks: np.ndarray):
        """Return (normalised blocks, mu, sigma); mu/sigma are (n, F)."""
        if self.revin:
            recent = blocks[:, -self.window:]
            mu = recent.mean(axis=1)
            sigma = np.maximum(recent.std(axis=1), SIGMA_FLOOR)
            return (blocks - mu[:, None]) / sigma[:, None], mu, sigma
        n, F = blocks.shape[0], blocks.shape[2]
        ones = np.ones((n, F), dtype=np.float32)
        return np.log1p(np.clip(blocks, 0, None)), 0 * ones, ones

    def _features(self, blocks: np.ndarray):
        normed, mu, sigma = self._normalise(blocks)
        feats = _block_features(normed, self._n_lag, self._roll_win, self.use_features)
        return feats[:, -self.window:], sigma

    def _xy(self, series: np.ndarray, origins):
        blocks = self._blocks(series, origins)
        X, sigma = self._features(blocks)
        last = blocks[:, -1]
        future = np.stack([series[t:t + self.forecast_horizon] for t in origins])
        y = (future - last[:, None]) / sigma[:, None]                  # (n, H, F)
        return X, y.reshape(len(origins), -1).astype(np.float32)

    # ── training ─────────────────────────────────────────────────────────────
    def fit(self, train, val=None, verbose: bool = True, max_train_windows: int | None = None) -> dict:
        """Fit on one series or a list of series; early-stop on the validation series.

        ``train[i]`` and ``val[i]`` must be consecutive segments of the same VM
        (validation windows read history from the end of the training segment).
        """
        torch, nn = _get_torch()
        from sklearn.preprocessing import StandardScaler

        torch.manual_seed(SEED)
        rng = np.random.default_rng(SEED)
        train_list = train if isinstance(train, (list, tuple)) else [train]
        if val is None:
            cuts = [int(len(s) * 0.85) for s in train_list]
            val_list = [s[c:] for s, c in zip(train_list, cuts)]
            train_list = [s[:c] for s, c in zip(train_list, cuts)]
        else:
            val_list = val if isinstance(val, (list, tuple)) else [val]

        H, t0 = self.forecast_horizon, time.time()
        Xtr, ytr, Xva, yva = [], [], [], []
        for tr, va in zip(train_list, val_list):
            full = np.vstack([tr, va]).astype(np.float32)
            n_tr = len(tr)
            o_tr = np.arange(self.min_history, n_tr - H + 1)
            o_va = np.arange(max(n_tr, self.min_history), len(full) - H + 1)
            if len(o_tr):
                X, y = self._xy(full, o_tr); Xtr.append(X); ytr.append(y)
            if len(o_va):
                X, y = self._xy(full, o_va); Xva.append(X); yva.append(y)
        Xtr, ytr = np.concatenate(Xtr), np.concatenate(ytr)
        Xva, yva = np.concatenate(Xva), np.concatenate(yva)
        max_train_windows = max_train_windows or MAX_TRAIN_WINDOWS
        if max_train_windows and len(Xtr) > max_train_windows:
            keep = rng.choice(len(Xtr), max_train_windows, replace=False)
            Xtr, ytr = Xtr[keep], ytr[keep]

        F_in = Xtr.shape[-1]
        self._scaler = StandardScaler().fit(Xtr.reshape(-1, F_in))
        self._target_scaler = StandardScaler().fit(ytr)

        def prep(X, y):
            Xs = self._scaler.transform(X.reshape(-1, F_in)).reshape(X.shape).astype(np.float32)
            return torch.tensor(Xs), torch.tensor(self._target_scaler.transform(y).astype(np.float32))

        X_tr, y_tr = prep(Xtr, ytr)
        X_va, y_va = prep(Xva, yva)
        if verbose:
            print(f"  LSTM: {len(X_tr):,} training windows from {len(train_list)} VM(s), "
                  f"{len(X_va):,} validation windows · config {self.config()}")

        members, member_info, first_history = [], [], None
        for k in range(self.n_seeds):
            torch.manual_seed(SEED + k)
            model, history, best_epoch, best_val = self._train_one(
                X_tr, y_tr, X_va, y_va, verbose, t0, k)
            members.append(model)
            member_info.append({"seed": SEED + k, "best_epoch": int(best_epoch),
                                "best_val_loss": round(float(best_val), 6), "epochs": len(history)})
            if first_history is None:
                first_history = history

        self._members = members
        self._model = members[0]
        self._ready = True
        self.training_info = {
            "history": first_history,
            "best_epoch": member_info[0]["best_epoch"],
            "best_val_loss": member_info[0]["best_val_loss"],
            "members": member_info,
            "n_seeds": self.n_seeds,
            "train_windows": int(len(X_tr)),
            "val_windows": int(len(X_va)),
            "train_vms": len(train_list),
            "seconds": round(time.time() - t0, 1),
            "config": self.config(),
        }
        return self.training_info

    def _train_one(self, X_tr, y_tr, X_va, y_va, verbose, t0, k):
        """Train one network with early stopping on validation loss."""
        torch, nn = _get_torch()
        dev = device()
        model = self._build_model().to(dev)
        optimizer = torch.optim.Adam(model.parameters(), lr=LR, weight_decay=1e-5)
        schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=3)

        def evaluate():
            model.eval()
            with torch.no_grad():
                tot = 0.0
                for s in range(0, len(X_va), 4096):
                    xb, yb = X_va[s:s + 4096].to(dev), y_va[s:s + 4096].to(dev)
                    tot += float(_pinball(model(xb), yb, self.quantiles)) * len(xb)
            return tot / len(X_va)

        history, best_val, best_state, best_epoch, stale = [], float("inf"), None, 0, 0
        for epoch in range(EPOCHS):
            model.train()
            perm = torch.randperm(len(X_tr))
            tr_loss, n_b = 0.0, 0
            for s in range(0, len(X_tr), BATCH_SIZE):
                idx = perm[s:s + BATCH_SIZE]
                optimizer.zero_grad()
                loss = _pinball(model(X_tr[idx].to(dev, non_blocking=True)),
                                y_tr[idx].to(dev, non_blocking=True), self.quantiles)
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                tr_loss += loss.item(); n_b += 1
            val_loss = evaluate()
            schedule.step(val_loss)
            history.append({"epoch": epoch + 1, "train_loss": round(tr_loss / max(n_b, 1), 6),
                            "val_loss": round(val_loss, 6)})
            if val_loss < best_val - 1e-6:
                best_val, best_epoch, stale = val_loss, epoch + 1, 0
                best_state = {kk: v.detach().clone() for kk, v in model.state_dict().items()}
            else:
                stale += 1
            if verbose:
                print(f"  LSTM[{k}] epoch {epoch + 1:3d}  train={history[-1]['train_loss']:.5f}  "
                      f"val={val_loss:.5f}  best={best_val:.5f}  ({time.time() - t0:.0f}s)")
            if stale >= PATIENCE:
                if verbose:
                    print(f"  LSTM[{k}] early stop at epoch {epoch + 1} (best epoch {best_epoch})")
                break
        model.load_state_dict(best_state)
        model.eval()
        return model, history, best_epoch, best_val

    # ── inference ────────────────────────────────────────────────────────────
    def _forward(self, blocks: np.ndarray) -> np.ndarray:
        """blocks (n, L, F) → forecasts (n, Q, H, F) in original units."""
        torch, _ = _get_torch()
        X, sigma = self._features(blocks)
        F_in = X.shape[-1]
        Xs = self._scaler.transform(X.reshape(-1, F_in)).reshape(X.shape).astype(np.float32)
        members = self._members or [self._model]
        outs = []
        with torch.no_grad():
            for s in range(0, len(Xs), 1024):
                xb = torch.tensor(Xs[s:s + 1024]).to(next(members[0].parameters()).device)
                outs.append(np.mean([m(xb).cpu().numpy() for m in members], axis=0))
        out = np.concatenate(outs)                                   # (n, Q, H*F), member average
        n, Q = out.shape[:2]
        width = getattr(self._target_scaler, "n_features_in_", out.shape[-1])
        delta = self._target_scaler.inverse_transform(out.reshape(-1, width)).reshape(
            n, Q, self.forecast_horizon, self.n_features)
        delta = delta * sigma[:, None, None, :]
        last = blocks[:, -1][:, None, None, :]
        return np.clip(last + delta, 0, 100)

    def _pad(self, history: np.ndarray) -> np.ndarray:
        history = np.asarray(history, dtype=np.float32)
        if len(history) < self.min_history:
            pad = np.repeat(history[:1], self.min_history - len(history), axis=0)
            history = np.vstack([pad, history])
        return history[-self.min_history:]

    def predict(self, history: np.ndarray) -> np.ndarray:
        """Median (P50) forecast, shape (horizon, 4)."""
        if not self._ready:
            raise RuntimeError("Model not trained. Call fit() or load() first.")
        return self._forward(self._pad(history)[None])[0, 0]

    def predict_quantiles(self, history: np.ndarray) -> dict:
        out = self._forward(self._pad(history)[None])[0]
        return {f"p{int(q * 100)}": out[i] for i, q in enumerate(self.quantiles)}

    def explain(self, history: np.ndarray) -> dict | None:
        """Attention weights behind one forecast (None without the attention layer).

        Returns the attention over the BiLSTM time steps (oldest → newest, sums
        to 1); with the CNN's MaxPool(2) each weight covers 2 input steps.
        Attention shows where the model *looked*, not a causal explanation.
        """
        if not self.use_attention:
            return None
        h = self._pad(history)
        out = self._forward(h[None])[0]                       # (Q, H, F)
        members = self._members or [self._model]
        weights = np.mean([m.attention.last_weights[0, :, 0].cpu().numpy() for m in members], axis=0)
        names = ("cpu", "memory", "network", "disk")
        recent = h[-self.window:]
        to_dict = lambda arr: {n: [round(float(v), 4) for v in arr[:, i]] for i, n in enumerate(names)}
        result = {
            "attention": [round(float(w), 6) for w in weights],
            "attention_step_span": self.window // len(weights),
            "history": to_dict(recent),
        }
        for i, q in enumerate(self.quantiles):
            result[f"p{int(q * 100)}"] = to_dict(out[i])
        return result

    def _batch(self, data: np.ndarray, origins) -> np.ndarray:
        data = np.asarray(data, dtype=np.float32)
        origins = np.asarray(origins)
        ok = origins >= self.min_history
        out = np.zeros((len(origins), len(self.quantiles), self.forecast_horizon, self.n_features))
        if ok.any():
            out[ok] = self._forward(self._blocks(data, origins[ok]))
        for i in np.where(~ok)[0]:
            out[i] = self._forward(self._pad(data[:origins[i]])[None])[0]
        return out

    def predict_batch(self, data: np.ndarray, origins) -> np.ndarray:
        """Median forecasts for many origins; origin t reads only data[:t]."""
        return self._batch(data, origins)[:, 0]

    def predict_batch_quantiles(self, data: np.ndarray, origins) -> dict:
        out = self._batch(data, origins)
        return {f"p{int(q * 100)}": out[:, i] for i, q in enumerate(self.quantiles)}

    # ── persistence ──────────────────────────────────────────────────────────
    def save(self, directory: str | None = None):
        torch, _ = _get_torch()
        d = directory or MODEL_DIR
        os.makedirs(d, exist_ok=True)
        members = self._members or [self._model]
        states = [{k: v.detach().cpu() for k, v in m.state_dict().items()} for m in members]
        torch.save(states if len(states) > 1 else states[0], os.path.join(d, "lstm_model.pt"))
        joblib.dump(self._scaler, os.path.join(d, "lstm_scaler.pkl"))
        joblib.dump(self._target_scaler, os.path.join(d, "lstm_target_scaler.pkl"))
        meta = {
            "architecture": "CNN-BiLSTM + temporal attention",
            "target": "change from last value, per-window normalised" if self.revin else "change from last value",
            "hidden_size": self.hidden, "window_size": self.window, "n_features": self.n_features,
            "forecast_horizon": self.forecast_horizon, "n_lag": self._n_lag,
            "roll_win": self._roll_win, **self.config(), "training": self.training_info,
        }
        with open(os.path.join(d, "lstm_meta.json"), "w") as fh:
            json.dump(meta, fh, indent=2)

    def load(self, directory: str | None = None) -> bool:
        torch, _ = _get_torch()
        d = directory or MODEL_DIR
        paths = [os.path.join(d, f) for f in ("lstm_model.pt", "lstm_scaler.pkl",
                                              "lstm_target_scaler.pkl", "lstm_meta.json")]
        if not all(os.path.exists(p) for p in paths):
            return False
        with open(paths[3]) as fh:
            meta = json.load(fh)
        # Older artifacts (single median head, no RevIN) load with these defaults.
        self.window = meta.get("window_size", WINDOW_SIZE)
        self.hidden = meta.get("hidden_size", HIDDEN_SIZE)
        self.n_features = meta.get("n_features", N_FEATURES)
        self.forecast_horizon = meta.get("forecast_horizon", FORECAST_HORIZON)
        self._n_lag, self._roll_win = meta.get("n_lag", N_LAG), meta.get("roll_win", ROLL_WIN)
        self.revin = meta.get("revin", False)
        self.quantiles = tuple(meta.get("quantiles", [0.5]))
        self.use_cnn = meta.get("use_cnn", True)
        self.use_attention = meta.get("use_attention", True)
        self.use_features = meta.get("use_features", True)
        self.training_info = meta.get("training", {})
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            obj = torch.load(paths[0], map_location="cpu", weights_only=True)
        states = obj if isinstance(obj, list) else [obj]
        self._members = []
        for st in states:
            net = self._build_model()
            net.load_state_dict(st)
            net.to(device()).eval()
            self._members.append(net)
        self._model = self._members[0]
        self.n_seeds = len(self._members)
        self._scaler = joblib.load(paths[1])
        self._target_scaler = joblib.load(paths[2])
        self._ready = True
        return True

    def is_ready(self) -> bool:
        return self._ready
