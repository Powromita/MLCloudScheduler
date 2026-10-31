"""
model/train_all.py
-------------------
Train every model on the same chronological split and write one summary.

  train segment (70%) → fit GBR, LSTM, ARIMA, anomaly detector
  val segment   (10%) → LSTM early stopping, ensemble weights, model selection
  test segment  (20%) → every reported metric

Usage:
    python model/train_all.py

Writes models/training_summary.json:
  {"meta": {...split, selected_model...},
   "<model>": {<test metrics>, "val": {<validation metrics>}, "training": {...}}}
"""

import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("MPLBACKEND", "Agg")

from model.config import (ALL_MODELS, FORECAST_MODELS, PROPOSED_MODEL, CONTEXT_SIZE, FORECAST_HORIZON, MODEL_DIR,  # noqa: E402
                          STEP_MINUTES)


def train_all(verbose: bool = True) -> dict:
    os.makedirs(MODEL_DIR, exist_ok=True)
    if os.environ.get("SKIP_TRAINING", "0").lower() in ("1", "true"):
        if verbose:
            print("SKIP_TRAINING is set — keeping existing models.")
        return {}

    from model.anomaly_detector import AnomalyDetector
    from model.arima_model import ARIMAForecaster
    from model.combined_model import CombinedForecaster
    from model.forecast_eval import evaluate_segment
    from model.gbr_model import GBRForecaster
    from model.inference import invalidate_cache
    from model.lstm_model import LSTMForecaster
    from model.training import best_model, load_primary, print_metrics, train_val, training_pool

    t0 = time.time()
    data, bounds = load_primary()
    train_data, val_data = train_val(data, bounds)
    pool_train, pool_val = training_pool(data, bounds)
    training: dict = {}
    errors: dict = {}

    def banner(text):
        if verbose:
            print("\n" + "─" * 60 + f"\n  {text}\n" + "─" * 60)

    if verbose:
        print("=" * 60)
        print("  ML Cloud Scheduler — training on Bitbrains GWA-T-12 (VM 193)")
        for seg, (a, b) in bounds.items():
            print(f"  {seg:5s}: steps {a:5d}–{b:5d}  ({(b - a) * STEP_MINUTES / 60 / 24:.1f} days)")
        print("=" * 60)

    if verbose:
        print(f"  Training pool: VM 193 + {len(pool_train) - 1} extra VMs (train/val segments only)")

    # REUSE_TRAINED=gbr,lstm skips refitting models already saved in MODEL_DIR.
    reuse = {m.strip() for m in os.environ.get("REUSE_TRAINED", "").split(",") if m.strip()}

    banner("[0/5] NLinear (linear baseline, same multi-VM training data)")
    try:
        from model.linear_model import NLinearForecaster
        nlin = NLinearForecaster()
        if "nlinear" in reuse and nlin.load():
            pass
        else:
            t_fit = time.time()
            nlin.fit(pool_train, verbose=verbose).save()
            nlin.training_info["seconds"] = round(time.time() - t_fit, 1)
        training["nlinear"] = nlin.training_info
    except Exception as exc:
        errors["nlinear"] = str(exc)

    banner("[1/5] GBR (baseline, same multi-VM training data)")
    gbr = GBRForecaster()
    try:
        if "gbr" in reuse and gbr.load():
            if verbose:
                print("  reusing saved GBR")
        else:
            t_fit = time.time()
            gbr.fit(pool_train, verbose=verbose)
            gbr.training_info["seconds"] = round(time.time() - t_fit, 1)
            gbr.save()
        training["gbr"] = gbr.training_info
    except Exception as exc:  # keep going so one failure doesn't block the rest
        errors["gbr"] = str(exc)

    banner("[2/5] CNN-BiLSTM (proposed; multi-VM, early stopping on validation)")
    lstm = LSTMForecaster()
    try:
        if "lstm" in reuse and lstm.load():
            if verbose:
                print("  reusing saved CNN-BiLSTM")
            training["lstm"] = lstm.training_info
        else:
            training["lstm"] = lstm.fit(pool_train, pool_val, verbose=verbose)
            lstm.save()
    except Exception as exc:
        errors["lstm"] = str(exc)

    banner("[3/5] ARIMA (order by AIC on training data)")
    arima = ARIMAForecaster()
    try:
        training["arima"] = arima.fit(train_data, verbose=verbose)
        arima.save()
    except Exception as exc:
        errors["arima"] = str(exc)

    banner("[4/5] Combined (adaptive CNN-BiLSTM + GBR ensemble)")
    try:
        combined = CombinedForecaster()
        training["combined"] = combined.fit(pool_train, pool_val, verbose=verbose,
                                            lstm=lstm, gbr=gbr)
        combined.save()
    except Exception as exc:
        errors["combined"] = str(exc)

    banner("[5/5] Anomaly detector (Isolation Forest on training data)")
    try:
        det = AnomalyDetector()
        training["anomaly"] = det.fit(train_data, verbose=verbose)
        det.save()
    except Exception as exc:
        errors["anomaly"] = str(exc)

    invalidate_cache()
    models = [m for m in ALL_MODELS if m not in errors]

    banner("Evaluating on validation and test segments")
    val_metrics, _ = evaluate_segment(data, *bounds["val"], models)
    test_metrics, _ = evaluate_segment(data, *bounds["test"], models)

    summary: dict = {}
    for mt in models:
        summary[mt] = dict(test_metrics[mt])
        summary[mt]["val"] = val_metrics[mt]
        if mt in training:
            summary[mt]["training"] = training[mt]
    for mt, msg in errors.items():
        summary[mt] = {"error": msg}
    if "anomaly" in training:
        summary["anomaly"] = training["anomaly"]

    # Model selection on *validation* data only. With evaluation VMs prepared,
    # use their validation segments too (a model that only fits VM 193 should
    # not be chosen); otherwise fall back to the primary VM's validation MAE.
    selection_scores = {m: summary[m]["val"]["mae"] for m in models if m in FORECAST_MODELS}
    selection_rule = "lowest validation MAE on the primary VM"
    selected = best_model(summary)
    try:
        from data.bitbrains_loader import list_vms
        from model.experiments import select_model_on_validation
        vms = list_vms()
        if vms:
            learned = [m for m in FORECAST_MODELS if m in models]
            if verbose:
                print(f"\n  Selecting the scheduling model on validation data of {len(vms) + 1} VMs…")
            selected, val_summary = select_model_on_validation(
                ["primary", *vms], learned, n_jobs=int(os.environ.get("TRAIN_JOBS", "1")))
            selection_scores = {m: val_summary[m]["mae_mean"] for m in learned}
            selection_rule = f"lowest mean validation MAE across {len(vms) + 1} VMs"
    except Exception as exc:  # selection must never break training
        if verbose:
            print(f"  (multi-VM selection skipped: {exc})")

    summary["meta"] = {
        "dataset": "Bitbrains GWA-T-12 fastStorage, VM 193",
        "n_steps": int(len(data)),
        "split": {k: list(v) for k, v in bounds.items()},
        "context_size": CONTEXT_SIZE,
        "forecast_horizon": FORECAST_HORIZON,
        "step_minutes": STEP_MINUTES,
        "metrics_segment": "test",
        "selected_model": PROPOSED_MODEL,
        "best_on_validation": selected,
        "selection_rule": "the proposed CNN-BiLSTM drives the scheduler by design",
        "best_on_validation_rule": selection_rule,
        "selection_val_mae": selection_scores,
        "elapsed_seconds": round(time.time() - t0, 1),
    }
    try:
        from model.repro import record
        summary["meta"]["reproducibility"] = record()
    except Exception:  # bookkeeping must never break training
        pass
    with open(os.path.join(MODEL_DIR, "training_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)

    if verbose:
        print("\n  Test-segment results (lower MAE is better; skill > 0 beats persistence)")
        for mt in models:
            print_metrics(mt, summary[mt])
        for mt, msg in errors.items():
            print(f"  {mt.upper():14s} ✗ {msg}")
        print(f"\n  Best on validation: {selected} ({selection_rule}); "
              f"scheduler uses the proposed model: {PROPOSED_MODEL}")
        print(f"  Total time: {summary['meta']['elapsed_seconds']}s")
    return summary


if __name__ == "__main__":
    train_all()
