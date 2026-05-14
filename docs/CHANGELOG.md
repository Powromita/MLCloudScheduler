# Change Log (Recent)

## 2026-05-14 — Accuracy metric + UI fixes

- Backend
  - Persisted `*_accuracy` fields for model comparison results (DB migration added).
  - `ml_model/services.py:get_model_status()` now falls back to `model/saved_models/training_summary.json` when DB training rows are missing. This makes trainer-only runs visible in the UI.
  - `compare_all_models()` saves `gbr_accuracy`, `lstm_accuracy`, `arima_accuracy`, and `combined_accuracy` to `ModelComparisonResult`.

- Frontend
  - Added accuracy displays across `Dashboard`, `Metrics`, `Training`, `Findings`, and `Model Comparison` pages.
  - Fixed crash on Model Comparison when metric objects were missing (safely detect readiness).
  - "Use Selected Dataset" now reliably overrides comparison parameters so the selected dataset is used.
  - Model Comparison results are saved to localStorage `model_accuracy_history` for quick access in the UI.

---
This file summarizes recent code changes to help update reports and slides.
