"""Ablation study for the CNN-BiLSTM: remove one component at a time.

Every variant is trained exactly like the main model (same multi-VM training
pool, same seed, early stopping on validation) except for the one change, and
is scored on the test segments of the primary VM and all evaluation VMs.
All variants (including "full") are single networks (one seed) so they are
compared like for like. The "ensemble" row is the main model in models/ (the
average of several seeds), so its numbers match the rest of the results.

Usage:
    python scripts/run_ablation.py --jobs 5

Writes outputs/experiments/ablation.json (read by the dashboard's CNN-BiLSTM page).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from model.config import EXPERIMENT_DIR, FORECAST_HORIZON, MODEL_DIR  # noqa: E402

VARIANTS = [
    # name, description, removed, LSTMForecaster kwargs, train on pool?
    ("ensemble", "Main model: full CNN-BiLSTM, average of several seeds (as reported in Results)",
     None, {}, True),
    ("full", "Full model, single seed: RevIN + features + CNN + BiLSTM + attention, multi-VM training",
     None, {"n_seeds": 1}, True),
    ("no_revin", "Without per-window normalisation (log1p + global scaling instead)",
     "per-window normalisation", {"revin": False, "n_seeds": 1}, True),
    ("no_cnn", "Without the Conv1D block (linear projection instead)",
     "CNN block", {"use_cnn": False, "n_seeds": 1}, True),
    ("no_attention", "Without temporal attention (last BiLSTM state instead)",
     "attention", {"use_attention": False, "n_seeds": 1}, True),
    ("no_features", "Without engineered lag/rolling features (raw normalised values only)",
     "feature engineering", {"use_features": False, "n_seeds": 1}, True),
    ("single_vm", "Trained on VM 193 only instead of the multi-VM pool",
     "multi-VM training", {"n_seeds": 1}, False),
]


def _mae(pred, actual):
    return float(np.mean([np.mean(np.abs(pred[..., i] - actual[..., i])) for i in range(actual.shape[-1])]))


def score(model, vm_ids, segment, stride):
    from data.bitbrains_loader import load_vm
    from model.baselines import PersistenceForecaster
    from model.data_split import split_bounds
    from model.forecast_eval import forecast_origins, targets

    rows = []
    for vm in vm_ids:
        data = load_vm(vm)
        start, end = split_bounds(len(data))[segment]
        origins = forecast_origins(len(data), start, end, stride)
        actual = targets(data, origins)
        mae = _mae(model.predict_batch(data, origins), actual)
        base = _mae(PersistenceForecaster().predict_batch(data, origins), actual)
        rows.append({"vm": vm, "mae": mae, "persistence": base, "skill": 1 - mae / base})
    return rows


def run_variant(spec, vm_ids, threads):
    import torch
    torch.set_num_threads(threads)
    from model.lstm_model import LSTMForecaster
    from model.training import load_primary, training_pool, train_val

    name, desc, removed, kwargs, pooled = spec
    t0 = time.time()
    model = LSTMForecaster(**kwargs)
    if name == "ensemble":
        if not model.load(MODEL_DIR):
            raise RuntimeError("Train the main model first (make train).")
        info = model.training_info
    else:
        data, bounds = load_primary()
        tr, va = training_pool(data, bounds) if pooled else train_val(data, bounds)
        info = model.fit(tr, va, verbose=False)
        out = ROOT / "outputs" / "ablation_models" / name
        model.save(str(out))
    val = score(model, vm_ids, "val", 3)
    test = score(model, vm_ids, "test", 1)
    return {"name": name, "description": desc, "removed": removed, "val": val, "test": test,
            "best_epoch": info.get("best_epoch"), "seconds": round(time.time() - t0, 1)}


def main():
    from data.bitbrains_loader import list_vms
    from model.experiments import bootstrap_ci

    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--jobs", type=int, default=5)
    parser.add_argument("--threads", type=int, default=2, help="torch threads per variant")
    args = parser.parse_args()

    vm_ids = ["primary"] + list_vms()
    print(f"Ablation: {len(VARIANTS)} variants on {len(vm_ids)} VMs ({args.jobs} in parallel)…")
    from joblib import Parallel, delayed
    results = Parallel(n_jobs=args.jobs, verbose=10)(
        delayed(run_variant)(spec, vm_ids, args.threads) for spec in VARIANTS)

    full_test = {r["vm"]: r["mae"] for r in next(x for x in results if x["name"] == "full")["test"]}
    variants = []
    for r in results:
        maes = [x["mae"] for x in r["test"]]
        m, lo, hi = bootstrap_ci(maes)
        sk, _, _ = bootstrap_ci([x["skill"] for x in r["test"]])
        diffs = [x["mae"] - full_test[x["vm"]] for x in r["test"]]
        variants.append({
            "name": r["name"], "description": r["description"], "removed": r["removed"],
            "val_mae": round(float(np.mean([x["mae"] for x in r["val"]])), 4),
            "test_mae_mean": round(m, 4), "test_mae_ci95": [round(lo, 4), round(hi, 4)],
            "skill_mean": round(sk, 4),
            "beats_persistence_vms": int(sum(x["skill"] > 0 for x in r["test"])),
            "worse_than_full_vms": int(sum(d > 0 for d in diffs)) if r["name"] not in ("full", "ensemble") else None,
            "n_vms": len(r["test"]), "best_epoch": r["best_epoch"], "seconds": r["seconds"],
        })
        print(f"  {r['name']:13s} test MAE {m:.3f} [{lo:.3f}, {hi:.3f}]  skill {sk:+.3f}  "
              f"beats persistence {variants[-1]['beats_persistence_vms']}/{len(r['test'])}")

    out = Path(EXPERIMENT_DIR)
    out.mkdir(parents=True, exist_ok=True)
    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "metric_note": (f"MAE in percentage points over 4 resources and {FORECAST_HORIZON} horizons, "
                        "test segments of the training VM + 30 unseen VMs; skill vs persistence. "
                        "Each variant changes one thing; everything else is identical."),
        "variants": variants,
    }
    with open(out / "ablation.json", "w") as fh:
        json.dump(payload, fh, indent=2)
    print(f"Wrote {out / 'ablation.json'}")


if __name__ == "__main__":
    os.environ.setdefault("MPLBACKEND", "Agg")
    main()
