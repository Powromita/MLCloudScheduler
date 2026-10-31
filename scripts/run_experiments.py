"""Run the research experiments and write tables, a JSON summary, and figures.

Evaluates every forecaster and scheduler on the held-out test period of the
primary VM and every prepared evaluation VM (see data/bitbrains_loader.py).

Usage:
    python scripts/run_experiments.py                # primary + all prepared VMs
    python scripts/run_experiments.py --vms 10       # primary + first 10 VMs
    python scripts/run_experiments.py --jobs 6       # parallel over VMs

Outputs (outputs/experiments/):
    summary.json              everything the frontend "Results" page shows
    forecast_by_vm.csv        one row per VM × model
    forecast_by_horizon.csv   one row per VM × model × horizon × resource
    scheduling_by_vm.csv      one row per VM × scheduler × target × delay
    fig_pareto.png            unmet demand vs average capacity (cost)
    fig_mae_by_horizon.png    error growth with forecast horizon
    fig_skill_by_vm.png       skill vs persistence on every VM
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
os.environ.setdefault("MPLBACKEND", "Agg")

import pandas as pd  # noqa: E402

from data.bitbrains_loader import list_vms  # noqa: E402
from model.config import ALL_MODELS, EXPERIMENT_DIR, RESOURCE_NAMES  # noqa: E402
from model.experiments import DEFAULT_DELAY, DEFAULT_TARGET, DELAYS, TARGETS, run_all  # noqa: E402
from model.training import selected_model  # noqa: E402

COLORS = {
    "reactive": "#c0392b", "oracle": "#7f8c8d", "persistence": "#e67e22",
    "moving_average": "#bdc3c7", "nlinear": "#c08457", "gbr": "#2e86de", "lstm": "#8e44ad",
    "arima": "#d4a017", "combined": "#27ae60",
}


def write_tables(results: list[dict], out: Path):
    rows = []
    for r in results:
        for mt, m in r["forecast"].items():
            row = {"vm": r["vm"], "model": mt, "mean_cpu": r["mean_cpu"]}
            row.update({k: v for k, v in m.items() if not isinstance(v, list)})
            rows.append(row)
    pd.DataFrame(rows).to_csv(out / "forecast_by_vm.csv", index=False)
    pd.DataFrame([h for r in results for h in r["horizon_rows"]]).to_csv(
        out / "forecast_by_horizon.csv", index=False)
    pd.DataFrame([s for r in results for s in r["scheduling"]]).to_csv(
        out / "scheduling_by_vm.csv", index=False)


def write_figures(summary: dict, results: list[dict], out: Path):
    import matplotlib.pyplot as plt

    selected = summary["meta"]["selected_model"]
    delays = summary["meta"]["delays"]
    lines = [
        ("reactive", "Reactive", COLORS["reactive"], "-"),
        ("predictive:persistence+margin", "Reactive + adaptive margin", COLORS["persistence"], "-"),
        (f"predictive:{selected}", f"Predictive ({selected})", COLORS.get(selected), ":"),
        (f"predictive:{selected}+margin", f"Predictive ({selected}) + adaptive margin",
         COLORS.get(selected), "-"),
        ("oracle", "Oracle (perfect forecast)", COLORS["oracle"], "--"),
    ]

    fig, axes = plt.subplots(1, len(delays), figsize=(6.5 * len(delays), 4.8), sharey=True)
    axes = axes if len(delays) > 1 else [axes]
    for ax, delay in zip(axes, delays):
        block = summary["scheduling"][str(delay)]
        for name, label, color, style in lines:
            by_t = block.get(name)
            if not by_t:
                continue
            ts = sorted(by_t, key=float)
            xs = [by_t[t]["avg_capacity"]["mean"] for t in ts]
            ys = [by_t[t]["sla_violation_rate"]["mean"] for t in ts]
            ax.plot(xs, ys, marker="o", label=label, color=color, linestyle=style)
            if name == "reactive":
                for t, x, y in zip(ts, xs, ys):
                    ax.annotate(f"{float(t):.0%}", (x, y), textcoords="offset points",
                                xytext=(4, 4), fontsize=7, color="#555")
        ax.set_title(f"Start-up delay {delay * 5} min")
        ax.set_xlabel("Average capacity (units)  →  higher cost")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Unmet demand (% of steps)")
    axes[-1].legend(fontsize=8)
    fig.suptitle(f"Cost vs unmet demand — {summary['meta']['n_vms']} VMs, test period "
                 "(labels = reactive target utilisation)", fontsize=10)
    fig.tight_layout()
    fig.savefig(out / "fig_pareto.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    for mt, m in summary["forecast"].items():
        ax.plot(range(1, len(m["horizon_mae"]) + 1), m["horizon_mae"], marker="o",
                label=mt, color=COLORS.get(mt))
    ax.set_xlabel("Forecast horizon (× 5 min)")
    ax.set_ylabel("MAE (percentage points)")
    ax.set_title("Forecast error by horizon (mean over VMs)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out / "fig_mae_by_horizon.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 4))
    learned = [m for m in summary["forecast"] if m != "persistence"]
    data = [[r["forecast"][m].get("skill") or 0 for r in results] for m in learned]
    ax.boxplot(data, tick_labels=learned)
    ax.axhline(0, color="#c0392b", linewidth=1)
    ax.set_ylabel("Skill vs persistence")
    ax.set_title("One point per VM — above the red line = better than repeating the last value")
    ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out / "fig_skill_by_vm.png", dpi=160)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--vms", type=int, default=None, help="number of extra VMs (default: all)")
    parser.add_argument("--jobs", type=int, default=1, help="parallel workers")
    parser.add_argument("--models", default=",".join(ALL_MODELS))
    parser.add_argument("--targets", default=",".join(str(t) for t in TARGETS))
    parser.add_argument("--delays", default=",".join(str(d) for d in DELAYS))
    args = parser.parse_args()

    extra = list_vms()
    if args.vms is not None:
        extra = extra[:args.vms]
    vm_ids = ["primary"] + extra
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    if "persistence" not in models:
        models.insert(0, "persistence")
    targets = tuple(sorted({float(t) for t in args.targets.split(",")} | {DEFAULT_TARGET}))
    delays = tuple(sorted({int(d) for d in args.delays.split(",")} | {DEFAULT_DELAY}))
    selected = selected_model()

    print(f"Running experiments on {len(vm_ids)} VMs · models={models} · "
          f"scheduler model={selected} (chosen on validation data)")
    if not extra:
        print("  (no extra VMs prepared — run `python data/bitbrains_loader.py --vms 30`)")

    results, summary = run_all(vm_ids, models, targets, delays, selected, n_jobs=args.jobs)
    summary["meta"]["vm_ids"] = vm_ids
    from model.lstm_model import SEED as LSTM_SEED
    from model.repro import record
    summary["meta"]["reproducibility"] = record({
        "seeds": {"lstm_base_seed": LSTM_SEED, "gbr_random_state": 42,
                  "evaluation_vm_selection": 7, "training_vm_selection": 11, "bootstrap": 0},
        "command": "python scripts/run_experiments.py " + " ".join(sys.argv[1:]),
    })
    summary["meta"]["resources"] = list(RESOURCE_NAMES)
    try:
        with open(ROOT / "models" / "training_summary.json") as fh:
            meta = json.load(fh).get("meta", {})
        summary["meta"]["selection_rule"] = meta.get("selection_rule")
        summary["meta"]["selection_val_mae"] = meta.get("selection_val_mae")
    except OSError:
        pass

    out = Path(EXPERIMENT_DIR)
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    write_tables(results, out)
    write_figures(summary, results, out)

    print("\nForecasting (test period, mean over VMs)")
    for mt, m in summary["forecast"].items():
        print(f"  {mt:15s} MAE {m['mae_mean']:.3f} {m['mae_ci95']}  skill {m['skill_mean']}  "
              f"beats persistence on {m['beats_persistence_vms']}/{len(vm_ids)}  "
              f"p_holm={m['p_vs_persistence_holm']}")
    for delay in delays:
        print(f"\nScheduling at target {DEFAULT_TARGET:.0%}, start-up delay {delay * 5} min")
        for name, by_t in summary["scheduling"][str(delay)].items():
            e = by_t.get(str(DEFAULT_TARGET))
            if e:
                eq = summary["equal_cost"][str(delay)].get(name, {}).get(str(DEFAULT_TARGET), {})
                print(f"  {name:36s} unmet {e['sla_violation_rate']['mean']:6.2f}%  "
                      f"capacity {e['avg_capacity']['mean']:6.2f}  "
                      f"unmet@reactive-cost {eq.get('unmet_at_equal_capacity')}")
    print("\nPaired Wilcoxon tests across VMs (Holm-corrected), default target")
    for key, t in summary["tests"].items():
        if t["target_util"] == DEFAULT_TARGET:
            print(f"  {key:95s} diff {t['mean_diff']:>8}  p_holm {t['p_holm']}")
    print(f"\nWrote results to {out}")


if __name__ == "__main__":
    main()
