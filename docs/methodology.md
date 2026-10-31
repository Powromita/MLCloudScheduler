# Methodology

How the study is designed, why, and what it cannot show. This is the document
to use for the report's method section and for viva questions.

## 1. Research question

> Can short-term forecasts of resource demand make an autoscaler provision
> capacity before load arrives, and so leave less demand unmet than a reactive
> autoscaler **at the same cost**?

Two separate questions are tested:

1. **Forecasting.** Are the learned forecasts more accurate than naive ones?
2. **Scheduling.** Do better forecasts reduce unmet demand once capacity cost is
   held equal?

They are kept separate because (1) can be true while (2) is false. A forecast
can have lower average error and still miss the sudden peaks that cause
overloads.

## 2. Data

* **Source:** Bitbrains GWA-T-12, fastStorage track. 1,250 business-critical VMs
  sampled every 5 minutes (Shen et al., CCGrid 2015).
* **Signals per VM (0–100):**
  * CPU = CPU usage %
  * memory = used / provisioned × 100
  * network = (rx + tx) / p99 × 100, clipped
  * disk = (read + write) / p99 × 100, clipped

  The p99 reference is computed on the training part of each VM only.
* **Training VM:** VM 193, first 5,000 steps (≈ 17 days).
* **Training pool:** 100 extra VMs (seed 11). Only their train/validation
  segments are used, to fit the CNN-BiLSTM and GBR. They are disjoint from the
  evaluation VMs.
* **Evaluation VMs:** 30 more VMs, drawn in a random order with a fixed seed (7)
  from the archive. Only busy, full-length traces are kept: ≥ 5,000 valid rows,
  mean CPU ≥ 5%, CPU std ≥ 2. The models never train on them.

See [data.md](data.md) for the loader and file layout.

## 3. Leak-free split

Every VM is split **in time order**, never shuffled:

| Segment | Share | Steps (5,000-step VM) | Used for |
|---|---|---|---|
| train | 70% | 0 – 3,500 | model parameters, scalers, ARIMA order, anomaly detector |
| validation | 10% | 3,500 – 4,000 | LSTM early stopping, ensemble weights, hyperparameter tuning, adopting Round 2, design choices |
| test | 20% | 4,000 – 5,000 | **every reported number** |

A forecast for step *t* may read history before *t*, from any segment. That is
the past, so it is legitimate input. No parameter is ever fitted on test
targets.

### What was wrong before (archived, not reported)

* GBR used a **shuffled** `train_test_split` on overlapping sliding windows, so
  test windows were near-copies of training windows.
* Each model was tested on a **different** slice, with a different horizon
  (ARIMA one step, others five). The comparison was not like-for-like.
* Scheduler simulations and "statistical validation" ran on trace offsets
  **inside the training data**.
* The statistical validation used 20 windows that overlapped by about 97% and
  treated them as independent samples.
* A pooled R² across resources hid per-resource R² values as low as −55.

The old code and its outputs are in `archive/pre-fix-snapshot/`.

## 4. Forecasting models

All models get the same 64-step history and forecast 5 steps (25 minutes) for
all four resources.

| Model | Role | Summary |
|---|---|---|
| Persistence | naive baseline | Every future step = last value. |
| Moving average | naive baseline | Every future step = mean of the last 6 steps (30 min). |
| NLinear | linear baseline | One linear layer per resource on the last 64 steps minus the last value (Zeng et al., AAAI 2023), fitted with ridge regression. |
| GBR | ML baseline | Gradient boosting on the last 20 steps; predicts the change from the last value. |
| ARIMA | statistical baseline | One per resource; (p,d,q) by AIC on training data; parameters fixed. |
| **CNN-BiLSTM** | **proposed** | Per-window normalisation (RevIN) → engineered features → Conv1D → 2 × BiLSTM → attention → P50/P90 heads. Trained on 101 VMs; average of 3 networks trained with different seeds. |
| Combined | experimental ensemble | CNN-BiLSTM + GBR, weighted per resource and horizon by recent observed errors. |

**Design choices made on validation data:**

* the change-from-last-value target (it made GBR beat persistence on validation)
* per-window normalisation and multi-VM training for the CNN-BiLSTM. Its mean
  validation MAE across 31 VMs went from 4.73 to 2.25, because it previously
  failed on quiet VMs. Doubling the training pool (Round 2, 51 → 101 VMs)
  brought it to 2.19; the new models were adopted only because validation
  improved.
* the CNN-BiLSTM hyperparameters (hidden size, dropout, learning rate, batch size; GPU search in Round 2 — the defaults won) and the ensemble's sharpness `p`
* the absolute-error loss
* the scheduler uses the proposed CNN-BiLSTM by design. The model with the
  lowest mean validation MAE across all VMs (currently the experimental
  ensemble) is recorded as `best_on_validation` in `training_summary.json`.
  Choosing on the training VM alone would be misleading: it does not show
  how a model generalises.

Two other ideas were tried on validation and **not adopted** because they did
not help:

* a quantile model of the upcoming peak
* "same time yesterday" features

## 5. Capacity model and schedulers

**Capacity model**

* The service runs *n* identical units, and each unit serves 10 points of every
  resource. So utilisation = demand ÷ (*n* × 10) × 100.
* *Unmet demand* = demand > capacity on any resource.
* *Overload* = utilisation above 80% for CPU or memory, or above 85% for network
  or disk.

**What every scheduler shares**

* **Sizing rule:** the fewest units that keep the busiest resource at or below
  the target utilisation.
* **Scale-down stabilisation:** the decision is the largest recommendation of
  the last 30 minutes (as in the Kubernetes HPA).
* **Start-up delay:** a scale-up becomes active 1 step (5 min) or 3 steps
  (15 min) after the decision. Scale-downs apply at the next step.

The schedulers differ only in the demand they plan for:

| Scheduler | Plans for |
|---|---|
| Reactive | the demand just observed |
| Predictive | the forecast peak over the steps the decision will cover |
| + adaptive margin | forecast + the 90th percentile of its own recent under-forecasts (last 24 h, per horizon and resource), using only errors already observed |
| Reactive + margin | persistence forecast + the same margin: the fair baseline for the margin |
| Oracle | the true future demand over the same steps: the upper bound |
| + anomaly headroom | target lowered 10% when the Isolation Forest / z-score detector flags the latest step (ablation) |

Sanity check (tested): a predictive scheduler fed the persistence forecast,
with no margin, makes exactly the same decisions as the reactive scheduler.

## 6. Metrics

* **MAE / RMSE** in percentage points, per resource, then averaged over the four
  resources (macro average). Pooling all resources would let differences in
  scale dominate.
* **Skill** = 1 − MAE / MAE(persistence) on the same windows.
* **CPU R²** is reported as the median across VMs. R² is not a headline metric
  for network and disk: they are near zero most of the time, so their R² is
  unstable.
* **Hit rate** = share of forecasts within ±5 percentage points.
* **Unmet demand** (% of steps) is the service-level metric. **Average
  capacity** is the cost.
* **Unmet at equal cost:** each scheduler's cost-vs-unmet curve, taken over all
  target utilisations, is interpolated at the capacity reactive uses. This stops
  a scheduler getting credit just for buying more capacity.

## 7. Statistics

* One VM = one independent sample (31 samples).
* Means are reported with 95% percentile-bootstrap confidence intervals
  (2,000 resamples).
* Differences are tested with paired two-sided Wilcoxon signed-rank tests
  across VMs, with Holm–Bonferroni correction within each family:
  * forecasts vs persistence
  * scheduler comparisons
* The test segment was not used for any choice.

## 8. Reproducing

```bash
make install      # Python + Node dependencies (make install-gpu for CUDA)
make data         # primary trace + 100 training VMs + 30 evaluation VMs (downloads ~134 MB once)
make train        # ~20 min with a GPU (~1.5 h CPU); writes models/ and models/training_summary.json
make experiments  # ~10 min with JOBS=6; writes outputs/experiments/
make ablation     # ~10 min with a GPU; writes outputs/experiments/ablation.json
make paper        # efficiency benchmark + LaTeX tables and PDF figures in outputs/paper/
```

All random seeds are fixed, so re-running gives the same numbers up to small
floating-point differences in PyTorch.

## 9. Limitations

* **It's a simulation.** The capacity model, unit size and start-up delay are
  simplifications of a real cluster.
* **One dataset at 5-minute resolution.** Sub-minute bursts are invisible.
* **Limited training data.** The learned models train on 101 VMs with about 12
  days of training data each; more VMs and longer traces would help the deep
  model most.
* **CPU dominates.** Memory, network and disk are low on most VMs, so CPU drives
  most scaling decisions.
* **Unmet demand counts steps,** not the size of the shortfall or request
  latency.
