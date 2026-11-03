# ML-Based Adaptive Cloud Resource Scheduling

[![tests](https://github.com/Floyd-Pinto/MLCloudScheduler/actions/workflows/tests.yml/badge.svg)](https://github.com/Floyd-Pinto/MLCloudScheduler/actions/workflows/tests.yml)

Final-year major project (B.Tech CSE, Sardar Patel Institute of Technology, 2026–27).

**Research question:** can short-term forecasts of resource demand make an
autoscaler provision capacity *before* load arrives, and so leave less demand
unmet than a reactive autoscaler at the same cost?

* **Proposed model:** a CNN-BiLSTM with per-window normalisation (RevIN),
  P50/P90 quantile heads and attention. It is trained on 101 Bitbrains
  GWA-T-12 VMs and tested on the held-out data of 31 VMs, 30 of which it
  never saw.
* **Compared against:** naive baselines (persistence, moving average), NLinear,
  GBR and ARIMA. An adaptive CNN-BiLSTM + GBR ensemble is included as an
  experiment.
* **Scheduling:** reactive, predictive and perfect-forecast (oracle)
  autoscalers in a simulator.

Django REST backend · React dashboard · Python 3.12+ · PyTorch (CUDA optional) · scikit-learn · statsmodels

---

## Results (test period of 31 VMs; 95% CIs; Holm-corrected paired Wilcoxon tests)

| Model | Role | MAE (pp) | Skill vs persistence | Beats persistence | p |
|---|---|---|---|---|---|
| Persistence | naive | 4.80 | — | — | — |
| NLinear | linear baseline | 4.87 | −3.5% | 10/31 | 0.43 |
| ARIMA | statistical baseline | 4.99 | −6.9% | 20/31 | 0.69 |
| GBR | ML baseline | 3.76 | +20.7% | 31/31 | < 0.001 |
| **CNN-BiLSTM** | **proposed** | **3.78** | **+20.3%** | **30/31** | **< 0.001** |
| Adaptive ensemble | experimental | 3.70 | +21.9% | 31/31 | < 0.001 |

* **Generalises:** the CNN-BiLSTM beats persistence on 30 of 31 VMs, including
  30 it never trained on.
* **Calibrated uncertainty:** 90.2% of actual values fall below its P90
  forecast (target 90%).
* **Fast:** one forecast takes 3 ms, 27× faster than GBR (86 ms). Training
  takes 7 minutes on a laptop GPU.
* **Tied with GBR:** 0.5% apart on MAE (better on 15/31 VMs, p = 0.41), lower
  RMSE and the best CPU R² of the single models; better than NLinear and
  ARIMA on all 31 VMs.
* **Ablation:** per-window normalisation (+6% error without it) and multi-VM
  training (worse than persistence on every VM without it) are what make it
  work.
* **Round 2:** doubling the training pool (51 → 101 VMs) lowered validation
  MAE 2.249 → 2.192; tuning confirmed the default hyperparameters.
* **Scheduling:** forecasts alone under-provision for sudden spikes. With an
  adaptive safety margin, the CNN-BiLSTM leaves less demand unmet than
  reactive (2.63% vs 3.16% of steps), but at more capacity. A reactive
  scheduler with the same margin does as well, and a perfect forecast would
  nearly eliminate unmet demand. Planning on the calibrated P90 output is the
  next step.

Full write-up: **[docs/PHASE_3_REVIEW.md](docs/PHASE_3_REVIEW.md)**. Paper
tables and figures are in `outputs/paper/`.

![Cost vs unmet demand](outputs/experiments/fig_pareto.png)

---

## Method in one paragraph

Each VM's trace is split in time order: 70% train, 10% validation (early
stopping, ensemble weights, every design choice) and 20% test (every reported
number). The learned models train on the training segments of 101 VMs and are
tested on 31 others' test segments. Every scheduler shares one sizing rule,
a 30-minute scale-down stabilisation and a VM start-up delay (5 or 15 min);
only the demand they plan for differs. Each VM is one statistical sample.
Details and limitations: [docs/methodology.md](docs/methodology.md).

---

## Quick start

Needs Git, Python 3.12+, Node.js 20+ and `make` (Windows: see
[docs/setup.md](docs/setup.md)).

```bash
git clone https://github.com/Floyd-Pinto/MLCloudScheduler.git
cd MLCloudScheduler
make install        # Python venv + pinned requirements + frontend packages
make install-gpu    # optional: CUDA PyTorch for NVIDIA GPUs
make migrate
make dev            # API http://localhost:8000 · dashboard http://localhost:5173
```

Then open http://localhost:5173. Full setup guide (Windows, GPU, Docker,
configuration): [docs/setup.md](docs/setup.md).

Trained models, processed traces and results are in the repo, so the
dashboard works straight away. To regenerate everything:

```bash
make reproduce      # data → train → experiments → ablation → paper
```

Or step by step:

| Target | Output | Time (laptop, RTX 3050) |
|---|---|---|
| `make data` | VM 193 + 100 training VMs + 30 evaluation VMs | ~2 min + one 134 MB download |
| `make train` | `models/` + `training_summary.json` | ~20 min |
| `make experiments` | `outputs/experiments/` | ~10 min |
| `make ablation` | `outputs/experiments/ablation.json` | ~10 min |
| `make paper` | `outputs/paper/` (LaTeX tables, PDF figures) | ~1 min |

Tests: `make test` runs the research-core (101), backend (70) and frontend
(37) suites. GitHub Actions runs them, plus lint and a production build, on
every push.

## Dashboard

| Section | Pages |
|---|---|
| Research | Overview · Methodology · CNN-BiLSTM (architecture, training curve, ablation, explain a forecast) · Results · Report (printable) |
| Data & Models | Dataset · Model Training (background jobs) · Model Comparison (forecast vs actual + P90 band) |
| Experiments | Scheduler Lab (reactive vs predictive vs oracle), What-if Simulator (your own workload) |
| Logs | Metrics · Run Logs · Anomaly Log |

## Repository

```text
model/        research core: split, models, metrics, schedulers, simulator, experiments
data/         Bitbrains loader              datasets/   processed traces
models/       trained artifacts             outputs/    experiments/ + paper/
scripts/      experiments, ablation, benchmark, paper export
backend/      Django REST API (7 apps)      frontend/   React dashboard
tests/        research-core tests           docs/       documentation
archive/      superseded code, docs and results (kept for reference)
```

## Documentation

* [Phase 3 review](docs/PHASE_3_REVIEW.md): results, claims, what to show.
* [Methodology](docs/methodology.md)
* [Models](docs/models.md)
* [Scheduling](docs/scheduling.md)
* [Data](docs/data.md)
* [Setup](docs/setup.md)
* [Architecture](docs/architecture.md)
* [API](docs/api.md)
* [Frontend](docs/frontend.md)
* [Report assets](docs/REPORT_ASSETS.md)
* [Phase 4 plan](docs/PHASE_4_PLAN.md)
* [Changelog](docs/CHANGELOG.md)

## Project status

| Phase | Dates | Scope | Status |
|---|---|---|---|
| 1 | Feb–Apr 2026 | CPU-only LSTM / ARIMA, reactive vs predictive simulator | done |
| 2 | Apr–May 2026 | Multi-resource models, anomaly detection, Django + React, Docker | done |
| 3 | May–Oct 2026 | Leak-free evaluation on Bitbrains, CNN-BiLSTM improvements, ablation, statistics, dashboard | done |
| 4 | Nov 2026 | CNN-BiLSTM forecaster driving Kubernetes autoscaling ([plan](docs/PHASE_4_PLAN.md)) | planned |

## Work done by

Floyd Pinto

## License

Code: [MIT](LICENSE). The Bitbrains GWA-T-12 traces are provided by the
Grid Workloads Archive (TU Delft) under their own terms; cite them as below.

## Dataset citation

S. Shen, V. van Beek, A. Iosup. *Statistical Characterization of
Business-Critical Workloads Hosted in Cloud Datacenters.* IEEE/ACM CCGrid 2015.
