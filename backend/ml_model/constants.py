"""Constants for the API, taken from the shared experiment contract in model/config.py."""

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from model.config import (ALL_MODELS, BASELINE_MODELS, CONTEXT_SIZE,  # noqa: E402,F401
                          FORECAST_HORIZON, FORECAST_MODELS, RESOURCE_NAMES)

MODEL_NAMES = FORECAST_MODELS          # models that are trained
WORKLOAD_PATTERN = "bitbrains_trace"
WINDOW_SIZE = CONTEXT_SIZE
