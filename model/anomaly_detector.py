"""
model/anomaly_detector.py
--------------------------
Anomaly detection module for multi-resource workload telemetry.

Combines two complementary detection strategies:
  1. Rolling Z-Score — detects sudden deviations within a sliding window
  2. Isolation Forest — detects structural anomalies in the 4-D feature space

An observation is flagged as anomalous if EITHER detector fires, providing
high recall for diverse anomaly types (point anomalies, contextual anomalies).

Integration with PredictiveScheduler (optional, ``anomaly_headroom``):
  When the latest observation is flagged, the scheduler lowers its target
  utilisation for that decision (e.g. 0.70 → 0.63), adding headroom.
  The experiments report this as an ablation.

The detector is fitted on the training segment and scores raw demand on the
same 0–100 trace scale (not utilisation relative to current capacity).
"""

import os
import numpy as np
import joblib

from model.config import MODEL_DIR  # honours ML_MODEL_DIR, like every other model

RESOURCE_NAMES = ["cpu", "memory", "network", "disk"]


class AnomalyDetector:
    """
    Multi-resource anomaly detector using Rolling Z-Score + Isolation Forest.

    Parameters
    ----------
    z_threshold : float
        Z-score threshold beyond which a point is flagged (default: 3.0).
    rolling_window : int
        Number of recent steps for computing rolling statistics.
    contamination : float
        Expected proportion of anomalies for Isolation Forest (default: 0.05).
    """

    def __init__(self, z_threshold: float = 3.0, rolling_window: int = 30,
                 contamination: float = 0.05):
        self.z_threshold    = z_threshold
        self.rolling_window = rolling_window
        self.contamination  = contamination
        self._iso_forest    = None
        self._history       = []       # list of [cpu, mem, net, disk] for rolling stats
        self._fitted        = False

    def fit(self, data: np.ndarray, verbose: bool = True) -> dict:
        """
        Fit the Isolation Forest on multivariate training data.

        Parameters
        ----------
        data : np.ndarray
            Shape (n_steps, 4).

        Returns
        -------
        dict
            Number of anomalies detected in training set (for diagnostics).
        """
        from sklearn.ensemble import IsolationForest

        if data.ndim == 1:
            data = data.reshape(-1, 1)

        self._iso_forest = IsolationForest(
            contamination=self.contamination,
            n_estimators=200,
            random_state=42,
            n_jobs=-1,
        )
        self._iso_forest.fit(data)

        # Diagnostics: count training anomalies
        train_preds = self._iso_forest.predict(data)
        n_anomalies = int((train_preds == -1).sum())
        n_total = len(data)

        self._fitted = True

        result = {
            "n_training_samples": n_total,
            "n_anomalies_detected": n_anomalies,
            "anomaly_rate": round(n_anomalies / max(n_total, 1) * 100, 2),
        }

        if verbose:
            print(f"  [AnomalyDetector] Fitted on {n_total} samples. "
                  f"Training anomalies: {n_anomalies} ({result['anomaly_rate']}%)")

        return result

    def check(self, observation: np.ndarray) -> dict:
        """
        Score one observation and add it to the rolling history.

        Parameters
        ----------
        observation : np.ndarray
            Shape (4,) or (1, 4) — [cpu, memory, network, disk] on the 0–100
            trace scale (the same scale the detector was trained on).

        Returns
        -------
        dict
            {"z_score_flag": bool, "iforest_flag": bool, "is_anomaly": bool}
        """
        observation = np.asarray(observation, dtype=float).reshape(1, -1)
        self._history.append(observation.flatten().tolist())
        if len(self._history) > self.rolling_window:
            self._history = self._history[-self.rolling_window:]

        # Strategy 1: rolling z-score against the recent window
        z_flag = False
        if len(self._history) >= self.rolling_window:
            recent = np.array(self._history)
            means = recent.mean(axis=0)
            stds = recent.std(axis=0) + 1e-8
            z_scores = np.abs((observation.flatten() - means) / stds)
            z_flag = bool(np.any(z_scores > self.z_threshold))

        # Strategy 2: Isolation Forest on the 4-D point
        iso_flag = False
        if self._iso_forest is not None:
            iso_flag = bool(self._iso_forest.predict(observation)[0] == -1)

        return {"z_score_flag": z_flag, "iforest_flag": iso_flag,
                "is_anomaly": z_flag or iso_flag}

    def detect(self, observation: np.ndarray) -> bool:
        """True if the observation is anomalous (see :meth:`check`)."""
        return self.check(observation)["is_anomaly"]

    def flags_batch(self, data: np.ndarray) -> dict:
        """Vectorised :meth:`check` over a whole series (history starts empty).

        Returns boolean arrays ``z_score_flag``, ``iforest_flag``, ``is_anomaly``.
        """
        data = np.asarray(data, dtype=float)
        n, w = len(data), self.rolling_window
        z = np.zeros(n, dtype=bool)
        if n >= w:
            windows = np.lib.stride_tricks.sliding_window_view(data, w, axis=0)  # (n-w+1, F, w)
            means = windows.mean(axis=2)
            stds = windows.std(axis=2) + 1e-8
            z[w - 1:] = np.any(np.abs((data[w - 1:] - means) / stds) > self.z_threshold, axis=1)
        iso = np.zeros(n, dtype=bool)
        if self._iso_forest is not None and n:
            iso = self._iso_forest.predict(data) == -1
        return {"z_score_flag": z, "iforest_flag": iso, "is_anomaly": z | iso}

    def detect_batch(self, data: np.ndarray) -> np.ndarray:
        """
        Detect anomalies in a batch of observations.

        Parameters
        ----------
        data : np.ndarray
            Shape (n_steps, 4).

        Returns
        -------
        np.ndarray
            Boolean array of shape (n_steps,) — True where anomalous.
        """
        flags = np.zeros(len(data), dtype=bool)
        for i, obs in enumerate(data):
            flags[i] = self.detect(obs)
        return flags

    def save(self, directory: str | None = None):
        d = directory or MODEL_DIR
        os.makedirs(d, exist_ok=True)
        if self._iso_forest is not None:
            joblib.dump(self._iso_forest, os.path.join(d, "anomaly_iforest.pkl"))
        meta = {
            "z_threshold":    self.z_threshold,
            "rolling_window": self.rolling_window,
            "contamination":  self.contamination,
        }
        import json
        with open(os.path.join(d, "anomaly_meta.json"), "w") as f:
            json.dump(meta, f, indent=2)

    def load(self, directory: str | None = None) -> bool:
        d = directory or MODEL_DIR
        iso_path  = os.path.join(d, "anomaly_iforest.pkl")
        meta_path = os.path.join(d, "anomaly_meta.json")
        if not os.path.exists(iso_path):
            return False
        self._iso_forest = joblib.load(iso_path)
        if os.path.exists(meta_path):
            import json
            with open(meta_path) as f:
                meta = json.load(f)
            self.z_threshold    = meta.get("z_threshold", 3.0)
            self.rolling_window = meta.get("rolling_window", 30)
            self.contamination  = meta.get("contamination", 0.05)
        self._fitted = True
        return True

    def is_ready(self) -> bool:
        return self._fitted

    def reset(self):
        """Reset rolling history (for new simulation runs)."""
        self._history = []
