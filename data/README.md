# data/ — Bitbrains loader

`bitbrains_loader.py` downloads the Bitbrains GWA-T-12 fastStorage archive
(once, into `datasets/cache/`). It turns each VM into four 0–100 channels (CPU,
memory, network, disk) and prepares the evaluation VMs.

```bash
python data/bitbrains_loader.py            # primary trace (VM 193) stats
python data/bitbrains_loader.py --vms 30   # + 30 evaluation VMs  (= make data)
```

Details: [docs/data.md](../docs/data.md).
