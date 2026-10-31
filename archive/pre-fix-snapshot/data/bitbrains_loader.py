"""
data/bitbrains_loader.py
------------------------------
Downloads and processes real-world traces from the Bitbrains GWA-T-12
cloud benchmark dataset (fastStorage trace).

Source: https://atlarge-research.com/gwa-t-12/
Citation: Shen et al., "Statistical Characterization of Business-Critical
          Workloads Hosted in Cloud Datacenters", IEEE/ACM CCGrid 2015.

The official Bitbrains dataset contains 11 columns sampled at 5-minute intervals:
  0: Timestamp [ms]
  1: CPU cores
  2: CPU capacity provisioned [MHZ]
  3: CPU usage [MHZ]
  4: CPU usage [%]
  5: Memory capacity provisioned [KB]
  6: Memory usage [KB]
  7: Disk read throughput [KB/s]
  8: Disk write throughput [KB/s]
  9: Network received throughput [KB/s]
  10: Network transmitted throughput [KB/s]

This loader extracts and processes:
  - Standard multi-resource trace (steps, 4): [cpu_usage, memory_usage, network_io, disk_io]
  - Full raw 11-column dataset (steps, 11) saved as bitbrains_trace_11col.npy / .csv
"""

import os
import sys
import time
import zipfile
import urllib.request
import urllib.error
import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW_DIR = os.path.join(REPO_ROOT, "datasets", "raw")
PROCESSED_DIR = os.path.join(REPO_ROOT, "datasets", "processed")
OUTPUT_PATH = os.path.join(PROCESSED_DIR, "bitbrains_trace_sample.npy")
CSV_OUTPUT_PATH = os.path.splitext(OUTPUT_PATH)[0] + ".csv"
FULL_11COL_PATH = os.path.join(RAW_DIR, "bitbrains_trace_11col.npy")
FULL_11COL_CSV = os.path.splitext(FULL_11COL_PATH)[0] + ".csv"

TRACE_URL = "https://atlarge-research.com/gwa-traces/gwa_t_12_fastStorage.zip"
CACHE_ZIP = "/tmp/gwa_t_12_fastStorage.zip"
CACHE_PART = CACHE_ZIP + ".part"
DOWNLOAD_TIMEOUT = 30
DOWNLOAD_CHUNK_SIZE = 1024 * 1024
DOWNLOAD_RETRIES = 4


def _to_standard_resources(raw_arr: np.ndarray) -> np.ndarray:
    """Normalise the raw Bitbrains columns into four scheduling resources."""
    cpu_usage = np.clip(raw_arr[:, 4], 0, 100)
    memory_usage = np.clip(raw_arr[:, 6] / np.maximum(raw_arr[:, 5], 1.0) * 100.0, 0, 100)
    network_total = raw_arr[:, 9] + raw_arr[:, 10]
    disk_total = raw_arr[:, 7] + raw_arr[:, 8]
    network_io = np.clip(network_total / max(float(np.percentile(network_total, 99)), 1.0) * 100.0, 0, 100)
    disk_io = np.clip(disk_total / max(float(np.percentile(disk_total, 99)), 1.0) * 100.0, 0, 100)
    return np.column_stack([cpu_usage, memory_usage, network_io, disk_io])


def _download_archive() -> str:
    """Download the source archive with progress and resumable retries."""
    for attempt in range(1, DOWNLOAD_RETRIES + 1):
        downloaded = os.path.getsize(CACHE_PART) if os.path.exists(CACHE_PART) else 0
        headers = {
            "User-Agent": "Mozilla/5.0 (ML-Cloud-Scheduler-Research/1.0)",
        }
        if downloaded:
            headers["Range"] = f"bytes={downloaded}-"

        try:
            request = urllib.request.Request(TRACE_URL, headers=headers)
            with urllib.request.urlopen(request, timeout=DOWNLOAD_TIMEOUT) as response:
                status = response.status
                if downloaded and status != 206:
                    downloaded = 0
                    os.remove(CACHE_PART)
                total = response.headers.get("Content-Length")
                total_bytes = downloaded + int(total) if total else None
                mode = "ab" if downloaded else "wb"
                with open(CACHE_PART, mode) as archive:
                    while True:
                        chunk = response.read(DOWNLOAD_CHUNK_SIZE)
                        if not chunk:
                            break
                        archive.write(chunk)
                        downloaded += len(chunk)
                        if total_bytes:
                            percent = downloaded / total_bytes * 100
                            print(
                                f"\r   Downloading: {percent:5.1f}% "
                                f"({downloaded / 1024**2:.1f}/{total_bytes / 1024**2:.1f} MB)",
                                end="",
                                flush=True,
                            )
                        else:
                            print(
                                f"\r   Downloaded: {downloaded / 1024**2:.1f} MB",
                                end="",
                                flush=True,
                            )
                print()

            os.replace(CACHE_PART, CACHE_ZIP)
            with zipfile.ZipFile(CACHE_ZIP) as archive:
                if archive.testzip() is not None:
                    raise zipfile.BadZipFile("Downloaded archive failed integrity check.")
            return CACHE_ZIP
        except (OSError, TimeoutError, urllib.error.URLError, zipfile.BadZipFile) as exc:
            if attempt == DOWNLOAD_RETRIES:
                raise RuntimeError(
                    f"Download failed after {DOWNLOAD_RETRIES} attempts. "
                    f"A partial file is retained at {CACHE_PART} so it can be resumed."
                ) from exc
            delay = 2 ** (attempt - 1)
            print(
                f"\n   Download interrupted ({exc}); retrying in {delay}s "
                f"({attempt}/{DOWNLOAD_RETRIES})..."
            )
            time.sleep(delay)


def download_and_process(output_path: str = OUTPUT_PATH, max_steps: int = 5000) -> np.ndarray:
    """
    Download and process the Bitbrains fastStorage dataset.
    Extracts representative VM activity and normalizes to [0, 100] scale.
    """
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    os.makedirs(RAW_DIR, exist_ok=True)
    print(f"📥 Fetching Bitbrains GWA-T-12 Cloud Traces from {TRACE_URL}...")
    zip_path = CACHE_ZIP

    try:
        archive_valid = False
        if os.path.exists(zip_path):
            try:
                with zipfile.ZipFile(zip_path) as archive:
                    archive.testzip()
                archive_valid = True
            except zipfile.BadZipFile:
                if not os.path.exists(CACHE_PART):
                    os.replace(zip_path, CACHE_PART)
                else:
                    os.remove(zip_path)

        if not archive_valid:
            zip_path = _download_archive()
            print(f"   ✓ Downloaded archive ({os.path.getsize(zip_path):,} bytes)")

        # Inspect and select representative active VM
        selected_vm = "fastStorage/2013-8/193.csv"
        with zipfile.ZipFile(zip_path) as z:
            namelist = set(z.namelist())
            if selected_vm not in namelist:
                # Find any available VM file
                csv_candidates = [n for n in namelist if n.endswith(".csv")]
                if not csv_candidates:
                    raise FileNotFoundError("No CSV files found in Bitbrains zip archive.")
                selected_vm = csv_candidates[0]

            with z.open(selected_vm) as f:
                lines = [line.decode("utf-8", errors="ignore").strip() for line in f.readlines()]

        raw_rows = []
        for line in lines[1:]:
            if not line:
                continue
            parts = [float(p.strip()) for p in line.split(";\t")]
            raw_rows.append(parts)

        raw_arr = np.array(raw_rows)
        # Filter valid steps where CPU capacity > 0
        valid_mask = raw_arr[:, 2] > 0
        raw_arr = raw_arr[valid_mask]

        if len(raw_arr) == 0:
            raise ValueError("Parsed Bitbrains trace contains 0 valid observations.")

        if len(raw_arr) > max_steps:
            raw_arr = raw_arr[:max_steps]

        data_4col = _to_standard_resources(raw_arr)
        np.save(output_path, data_4col)
        pd.DataFrame(data_4col, columns=["cpu_usage", "memory_usage", "network_io", "disk_io"]).round(4).to_csv(
            os.path.splitext(output_path)[0] + ".csv", index=False
        )

        # Save full 11-column dataset
        np.save(FULL_11COL_PATH, raw_arr)
        col_names = [
            "timestamp_ms", "cpu_cores", "cpu_capacity_mhz", "cpu_usage_mhz",
            "cpu_usage_pct", "mem_capacity_kb", "mem_usage_kb",
            "disk_read_kb_s", "disk_write_kb_s", "net_recv_kb_s", "net_trans_kb_s",
        ]
        df_11col = pd.DataFrame(raw_arr, columns=col_names)
        df_11col["disk_io_pct"] = data_4col[:, 3].round(4)
        df_11col.to_csv(FULL_11COL_CSV, index=False)

        print(f"   ✓ Processed {data_4col.shape[0]} steps from Bitbrains GWA-T-12 VM {selected_vm}")
        print(f"   💾 Saved standard trace to {output_path}")
        print(f"   💾 Saved full 11-column trace to {FULL_11COL_PATH}")
        return data_4col

    except Exception as exc:
        raise RuntimeError(f"Unable to obtain the real Bitbrains trace: {exc}") from exc


def load(output_path: str = OUTPUT_PATH) -> np.ndarray:
    """Load the four-resource trace, rebuilding it from the checked-in raw CSV."""
    if os.path.exists(FULL_11COL_CSV):
        raw = pd.read_csv(FULL_11COL_CSV).iloc[:, :11].to_numpy(dtype=float)
        data = _to_standard_resources(raw)
        np.save(output_path, data)
        pd.DataFrame(data, columns=["cpu_usage", "memory_usage", "network_io", "disk_io"]).round(4).to_csv(
            os.path.splitext(output_path)[0] + ".csv", index=False
        )
        return data
    if os.path.exists(output_path) and np.load(output_path).shape[1] == 4:
        return np.load(output_path)
    csv_path = os.path.splitext(output_path)[0] + ".csv"
    if os.path.exists(csv_path):
        data = np.loadtxt(csv_path, delimiter=",", skiprows=1)
        if data.ndim == 2 and data.shape[1] == 4:
            return data
    return download_and_process(output_path=output_path)


if __name__ == "__main__":
    d = load()
    print("Bitbrains trace sample shape:", d.shape)
    print("Summary stats:")
    print("  CPU range:", d[:, 0].min(), d[:, 0].max(), "mean:", d[:, 0].mean())
    print("  MEM range:", d[:, 1].min(), d[:, 1].max(), "mean:", d[:, 1].mean())
    print("  NET range:", d[:, 2].min(), d[:, 2].max(), "mean:", d[:, 2].mean())
