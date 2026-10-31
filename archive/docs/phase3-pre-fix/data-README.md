# Dataset Directory

This directory contains the real-world dataset and loader used by the ML
pipeline.

## Bitbrains GWA-T-12

[`bitbrains_loader.py`](bitbrains_loader.py) loads the Bitbrains fastStorage
trace and exposes four normalized resource channels:

1. CPU usage
2. Memory usage
3. Network I/O
4. Disk I/O

The checked-in files are separated by lifecycle:

| File | Description |
| --- | --- |
| `datasets/raw/bitbrains_trace_11col.csv` | Raw Bitbrains metrics with 11 source columns |
| `datasets/raw/bitbrains_trace_11col.npy` | NumPy version of the raw 11-column trace |
| `datasets/processed/bitbrains_trace_sample.csv` | Normalized four-resource trace |
| `datasets/processed/bitbrains_trace_sample.npy` | NumPy version of the normalized trace |

All normalized resource values are scaled to `[0, 100]`.

## Usage

Use the repository command to regenerate the processed files:

```bash
make download-data
```

Or run the loader directly:

```bash
python data/bitbrains_loader.py
```

The loader downloads the source archive with progress reporting, retries, and
resume support if the connection is interrupted. The download cache is stored
in `/tmp`; an interrupted transfer is retained as
`/tmp/gwa_t_12_fastStorage.zip.part`.

For normal application use, load the checked-in raw trace without downloading:

```bash
python -c "from data.bitbrains_loader import load; print(load().shape)"
```
