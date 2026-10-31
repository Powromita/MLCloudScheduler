# Data

## Source

Bitbrains GWA-T-12 fastStorage, from https://atlarge-research.com/gwa-t-12/.
It has one CSV per VM with 11 columns sampled every 5 minutes:

| # | Column | Used for |
|---|---|---|
| 0 | Timestamp [ms] | — |
| 1 | CPU cores | — |
| 2 | CPU capacity provisioned [MHz] | dropping rows with no capacity |
| 3 | CPU usage [MHz] | — |
| 4 | CPU usage [%] | **cpu** |
| 5 | Memory capacity provisioned [KB] | memory denominator |
| 6 | Memory usage [KB] | **memory** |
| 7, 8 | Disk read / write [KB/s] | **disk** = (7 + 8) / p99 |
| 9, 10 | Network received / transmitted [KB/s] | **network** = (9 + 10) / p99 |

The p99 reference for network and disk is taken from the training part (first
70%) of each VM. All four channels are clipped to 0–100.

## Files

```text
datasets/
├── raw/bitbrains_trace_11col.csv        # VM 193, raw 11 columns (first 5,000 rows)
├── processed/
│   ├── bitbrains_trace_sample.npy/.csv  # VM 193, 4 channels — the training VM
│   ├── train_vms/<id>.npy + index.json  # 100 extra training VMs (train/val segments used)
│   └── vms/<id>.npy + index.json        # 30 evaluation VMs + how they were chosen
└── cache/gwa_t_12_fastStorage.zip       # full archive (134 MB, git-ignored)
```

## Loader — `data/bitbrains_loader.py`

| Function | What it does |
|---|---|
| `load()` | Returns the primary trace `(5000, 4)`. Read-only: it rebuilds from the raw CSV only if the processed file is missing. |
| `build_primary()` | Rebuilds the primary trace from the raw CSV, or from the archive. |
| `prepare_vm_collection(n_vms=30, seed=7)` | Picks busy, full-length evaluation VMs (excluding VM 193) and saves them. |
| `prepare_training_pool(n_vms=TRAIN_POOL_SIZE (100), seed=11)` | Picks extra *training* VMs with the same rules, excluding VM 193 and every evaluation VM. |
| `list_vms()`, `load_vm(id)` | Access the evaluation VMs. `load_vm("primary")` returns VM 193. |
| `list_train_vms()`, `load_train_vm(id)` | Access the training-pool VMs. |
| `ensure_archive()` | Downloads the archive with resume support. Set `BITBRAINS_ZIP` to use a copy elsewhere. |

```bash
python data/bitbrains_loader.py              # show primary trace stats
python data/bitbrains_loader.py --rebuild    # rebuild it from the raw CSV
python data/bitbrains_loader.py --vms 30 --train-vms 100   # evaluation + training VMs (= make data)
```

## Slicing — `model/workload_generator.py`

* `generate_multivariate(pattern, steps, seed, segment=None)` returns a
  contiguous slice. `seed` is a **start offset** in steps, not a random seed;
  the name is kept for API compatibility.
* With `segment="test"`, the slice and its offset are taken inside the test
  segment.
* `test_slice_with_context(steps, offset)` returns `(array, warmup)`. The first
  `warmup` rows are the history just before the slice; the API uses it for
  every scheduler run and model comparison.

## Training pool

The CNN-BiLSTM, GBR and the ensemble weights are fitted on the **training
segments** of VM 193 plus the 100 training-pool VMs (about 350,000 windows; the CNN-BiLSTM samples 120,000 of them), with
early stopping on their **validation segments**. Their test segments are never
used. The 30 evaluation VMs are disjoint from the pool, so every result on them
is on VMs the models have never seen. `model.training.training_pool()` returns
the train/validation lists.

## Split — `model/data_split.py`

`split_bounds(n)` returns `{"train": (0, 0.7n), "val": (0.7n, 0.8n), "test": (0.8n, n)}`.
It is used everywhere, so every model and every experiment sees the same
boundaries.
