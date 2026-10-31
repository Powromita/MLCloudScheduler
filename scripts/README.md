# scripts/

| Script | Purpose | Make target |
|---|---|---|
| `run_experiments.py` | Multi-VM study on held-out test periods (forecasting + scheduling). Writes `outputs/experiments/summary.json`, CSV tables and figures. | `make experiments` |
| `benchmark_models.py` | Model size, training time, single-forecast latency and batch throughput → `outputs/experiments/efficiency.json`. | `make paper` |
| `export_paper.py` | LaTeX tables (booktabs) and PDF figures for the paper → `outputs/paper/`. | `make paper` |
| `run_ablation.py` | CNN-BiLSTM ablation: retrains the model with one component removed at a time and scores each variant on the same VMs. Writes `outputs/experiments/ablation.json`. | `make ablation` |

```bash
python scripts/run_experiments.py --jobs 6          # all prepared VMs
python scripts/run_experiments.py --vms 5 --jobs 2  # quick run
python scripts/run_ablation.py --jobs 3 --threads 2 # ~10 min with a GPU
MPLBACKEND=Agg python scripts/benchmark_models.py && python scripts/export_paper.py   # = make paper
```

All of them need the trained models in `models/` (run `make train` first).
