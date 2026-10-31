"""
model/config.py
---------------
Single source of truth for the experiment contract shared by training,
inference, evaluation, the scheduler simulation, and the Django backend.

Changing a value here changes it everywhere, so every model is trained and
evaluated under exactly the same conditions.
"""

import os

# ── Signals ───────────────────────────────────────────────────────────────────
# Every trace row holds four utilisation channels on a 0–100 scale.
RESOURCE_NAMES = ("cpu", "memory", "network", "disk")
N_FEATURES = len(RESOURCE_NAMES)
STEP_MINUTES = 5            # Bitbrains sampling interval

# ── Forecasting contract ─────────────────────────────────────────────────────
FORECAST_HORIZON = 5        # predict t+1 … t+5 (5 → 25 minutes ahead)
CONTEXT_SIZE = 64           # history rows handed to every forecaster
GBR_WINDOW = 20             # GBR uses the last 20 rows of the context

FORECAST_MODELS = ("nlinear", "gbr", "arima", "lstm", "combined")
BASELINE_MODELS = ("persistence", "moving_average")
ALL_MODELS = BASELINE_MODELS + FORECAST_MODELS

# The proposed model drives the predictive scheduler (a design choice, not a
# test-set result). The experimental ensemble is evaluated alongside it.
PROPOSED_MODEL = "lstm"

# A forecast counts as a "hit" when it is within this many percentage points.
HIT_TOLERANCE_PP = 5.0

# ── Chronological split (fractions of each VM's trace) ───────────────────────
# train: fit model parameters and scalers
# val:   early stopping, ensemble weights, model selection
# test:  every number that is reported — never touched during training
TRAIN_FRACTION = 0.70
VAL_FRACTION = 0.10
TEST_FRACTION = 1.0 - TRAIN_FRACTION - VAL_FRACTION

# ── Multi-VM training pool ───────────────────────────────────────────────────
# Extra VMs whose train/val segments are used to fit the learned models. They
# are disjoint from the 30 evaluation VMs, which stay unseen.
TRAIN_POOL_SIZE = 100

# ── Paths ─────────────────────────────────────────────────────────────────────
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# ML_MODEL_DIR lets training write to a staging folder without touching models/.
MODEL_DIR = os.environ.get("ML_MODEL_DIR", os.path.join(REPO_ROOT, "models"))
OUTPUT_DIR = os.path.join(REPO_ROOT, "outputs")
EXPERIMENT_DIR = os.path.join(OUTPUT_DIR, "experiments")
