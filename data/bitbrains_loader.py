"""
data/bitbrains_loader.py
------------------------
Loads real-world traces from the Bitbrains GWA-T-12 cloud dataset
(fastStorage track, 1,250 VMs, 5-minute samples).

Source:   https://atlarge-research.com/gwa-t-12/
Citation: Shen et al., "Statistical Characterization of Business-Critical
          Workloads Hosted in Cloud Datacenters", IEEE/ACM CCGrid 2015.

Raw columns (11, separated by ";\\t"):
  0 Timestamp [ms]            6 Memory usage [KB]
  1 CPU cores                 7 Disk read throughput [KB/s]
  2 CPU capacity [MHz]        8 Disk write throughput [KB/s]
  3 CPU usage [MHz]           9 Network received [KB/s]
  4 CPU usage [%]            10 Network transmitted [KB/s]
  5 Memory capacity [KB]

Each VM becomes a (steps, 4) array of [cpu, memory, network, disk] on 0–100:
  cpu     = CPU usage %
  memory  = memory usage / memory capacity × 100
  network = (rx + tx) / p99 × 100, clipped
  disk    = (read + write) / p99 × 100, clipped
The p99 reference is computed on the *training* part of each VM only, so
no information from the test period leaks into the scaling.

Two datasets are produced:
  * Primary VM  – datasets/processed/bitbrains_trace_sample.npy
                  (VM 193, first 5,000 steps ≈ 17 days). Models train here.
  * VM collection – datasets/processed/vms/<id>.npy (+ index.json)
                  Unseen VMs used to test how well results generalise.

Usage:
    python data/bitbrains_loader.py                # primary VM
    python data/bitbrains_loader.py --vms 30       # + 30 evaluation VMs
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
import zipfile

import numpy as np
import pandas as pd

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from model.config import TRAIN_FRACTION, TRAIN_POOL_SIZE  # noqa: E402

RAW_DIR = os.path.join(REPO_ROOT, "datasets", "raw")
PROCESSED_DIR = os.path.join(REPO_ROOT, "datasets", "processed")
CACHE_DIR = os.path.join(REPO_ROOT, "datasets", "cache")
VM_DIR = os.path.join(PROCESSED_DIR, "vms")
VM_INDEX = os.path.join(VM_DIR, "index.json")
TRAIN_VM_DIR = os.path.join(PROCESSED_DIR, "train_vms")
TRAIN_VM_INDEX = os.path.join(TRAIN_VM_DIR, "index.json")

OUTPUT_PATH = os.path.join(PROCESSED_DIR, "bitbrains_trace_sample.npy")
CSV_OUTPUT_PATH = os.path.splitext(OUTPUT_PATH)[0] + ".csv"
FULL_11COL_CSV = os.path.join(RAW_DIR, "bitbrains_trace_11col.csv")

TRACE_URL = "https://atlarge-research.com/gwa-traces/gwa_t_12_fastStorage.zip"
ARCHIVE_PATH = os.environ.get(
    "BITBRAINS_ZIP", os.path.join(CACHE_DIR, "gwa_t_12_fastStorage.zip")
)

PRIMARY_VM = "fastStorage/2013-8/193.csv"
MAX_STEPS = 5000
RESOURCE_COLUMNS = ["cpu_usage", "memory_usage", "network_io", "disk_io"]
RAW_COLUMNS = [
    "timestamp_ms", "cpu_cores", "cpu_capacity_mhz", "cpu_usage_mhz",
    "cpu_usage_pct", "mem_capacity_kb", "mem_usage_kb",
    "disk_read_kb_s", "disk_write_kb_s", "net_recv_kb_s", "net_trans_kb_s",
]

# A VM is used for evaluation only if it is long enough and actually busy.
MIN_MEAN_CPU = 5.0
MIN_STD_CPU = 2.0


# ── Normalisation ─────────────────────────────────────────────────────────────
def to_standard_resources(raw: np.ndarray) -> np.ndarray:
    """Convert raw 11-column rows into the four 0–100 scheduling channels."""
    cpu = np.clip(raw[:, 4], 0, 100)
    memory = np.clip(raw[:, 6] / np.maximum(raw[:, 5], 1.0) * 100.0, 0, 100)
    network_total = raw[:, 9] + raw[:, 10]
    disk_total = raw[:, 7] + raw[:, 8]

    n_train = max(int(round(len(raw) * TRAIN_FRACTION)), 1)
    net_ref = max(float(np.percentile(network_total[:n_train], 99)), 1.0)
    disk_ref = max(float(np.percentile(disk_total[:n_train], 99)), 1.0)

    network = np.clip(network_total / net_ref * 100.0, 0, 100)
    disk = np.clip(disk_total / disk_ref * 100.0, 0, 100)
    return np.column_stack([cpu, memory, network, disk])


def _parse_vm_csv(text: str) -> np.ndarray:
    rows = []
    for line in text.splitlines()[1:]:
        line = line.strip()
        if not line:
            continue
        try:
            rows.append([float(p.strip()) for p in line.split(";")])
        except ValueError:
            continue
    raw = np.array([r for r in rows if len(r) == 11], dtype=float)
    if raw.size == 0:
        return np.empty((0, 11))
    return raw[raw[:, 2] > 0]  # drop rows with no provisioned CPU


# ── Archive download ──────────────────────────────────────────────────────────
def _archive_is_valid(path: str) -> bool:
    try:
        with zipfile.ZipFile(path) as archive:
            return len(archive.namelist()) > 0
    except (zipfile.BadZipFile, OSError):
        return False


def ensure_archive(retries: int = 4) -> str:
    """Return a path to the full fastStorage archive, downloading if needed."""
    if os.path.exists(ARCHIVE_PATH) and _archive_is_valid(ARCHIVE_PATH):
        return ARCHIVE_PATH

    os.makedirs(os.path.dirname(ARCHIVE_PATH), exist_ok=True)
    part = ARCHIVE_PATH + ".part"
    print(f"Downloading Bitbrains GWA-T-12 fastStorage (~134 MB) from {TRACE_URL}")
    for attempt in range(1, retries + 1):
        done = os.path.getsize(part) if os.path.exists(part) else 0
        headers = {"User-Agent": "ML-Cloud-Scheduler-Research/1.0"}
        if done:
            headers["Range"] = f"bytes={done}-"
        try:
            request = urllib.request.Request(TRACE_URL, headers=headers)
            with urllib.request.urlopen(request, timeout=30) as response:
                if done and response.status != 206:
                    done = 0
                mode = "ab" if done else "wb"
                with open(part, mode) as fh:
                    while chunk := response.read(1024 * 1024):
                        fh.write(chunk)
                        done += len(chunk)
                        print(f"\r  {done / 1024**2:6.1f} MB", end="", flush=True)
            print()
            os.replace(part, ARCHIVE_PATH)
            if _archive_is_valid(ARCHIVE_PATH):
                return ARCHIVE_PATH
            raise zipfile.BadZipFile("downloaded archive is incomplete")
        except (OSError, urllib.error.URLError, zipfile.BadZipFile) as exc:
            if attempt == retries:
                raise RuntimeError(f"Could not download the Bitbrains archive: {exc}") from exc
            print(f"\n  retrying ({attempt}/{retries}) after error: {exc}")
            time.sleep(2 ** attempt)
    raise RuntimeError("unreachable")


# ── Primary VM ────────────────────────────────────────────────────────────────
def _save_primary(raw: np.ndarray) -> np.ndarray:
    os.makedirs(PROCESSED_DIR, exist_ok=True)
    os.makedirs(RAW_DIR, exist_ok=True)
    data = to_standard_resources(raw)
    np.save(OUTPUT_PATH, data)
    pd.DataFrame(data, columns=RESOURCE_COLUMNS).round(4).to_csv(CSV_OUTPUT_PATH, index=False)
    if not os.path.exists(FULL_11COL_CSV):
        pd.DataFrame(raw, columns=RAW_COLUMNS).to_csv(FULL_11COL_CSV, index=False)
    return data


def build_primary() -> np.ndarray:
    """(Re)build the primary trace from the raw CSV, or from the archive."""
    if os.path.exists(FULL_11COL_CSV):
        raw = pd.read_csv(FULL_11COL_CSV).iloc[:, :11].to_numpy(dtype=float)
    else:
        with zipfile.ZipFile(ensure_archive()) as archive:
            raw = _parse_vm_csv(archive.read(PRIMARY_VM).decode("utf-8", "ignore"))
    return _save_primary(raw[:MAX_STEPS])


def load(output_path: str = OUTPUT_PATH) -> np.ndarray:
    """Load the primary four-resource trace. Read-only unless it is missing."""
    if os.path.exists(output_path):
        data = np.load(output_path)
        if data.ndim == 2 and data.shape[1] == 4:
            return data
    return build_primary()


# ── VM collection for generalisation experiments ─────────────────────────────
def prepare_vm_collection(n_vms: int = 30, seed: int = 7) -> list[str]:
    """Pick ``n_vms`` busy, full-length VMs (excluding the primary) and save them."""
    rng = np.random.default_rng(seed)
    os.makedirs(VM_DIR, exist_ok=True)
    with zipfile.ZipFile(ensure_archive()) as archive:
        names = sorted(n for n in archive.namelist() if n.endswith(".csv") and n != PRIMARY_VM)
        order = rng.permutation(len(names))
        chosen: list[dict] = []
        for idx in order:
            if len(chosen) >= n_vms:
                break
            name = names[idx]
            raw = _parse_vm_csv(archive.read(name).decode("utf-8", "ignore"))
            if len(raw) < MAX_STEPS:
                continue
            raw = raw[:MAX_STEPS]
            if raw[:, 4].mean() < MIN_MEAN_CPU or raw[:, 4].std() < MIN_STD_CPU:
                continue
            vm_id = os.path.splitext(os.path.basename(name))[0]
            np.save(os.path.join(VM_DIR, f"{vm_id}.npy"), to_standard_resources(raw))
            chosen.append({
                "vm_id": vm_id,
                "source": name,
                "mean_cpu": round(float(raw[:, 4].mean()), 2),
            })
            print(f"  ✓ VM {vm_id:>5}  mean CPU {chosen[-1]['mean_cpu']:5.1f}%")

    index = {
        "seed": seed,
        "steps_per_vm": MAX_STEPS,
        "selection": (
            f"random order (seed={seed}); >= {MAX_STEPS} valid rows; "
            f"mean CPU >= {MIN_MEAN_CPU}%; CPU std >= {MIN_STD_CPU}; primary VM excluded"
        ),
        "vms": chosen,
    }
    with open(VM_INDEX, "w") as fh:
        json.dump(index, fh, indent=2)
    return [vm["vm_id"] for vm in chosen]


def prepare_training_pool(n_vms: int = TRAIN_POOL_SIZE, seed: int = 11) -> list[str]:
    """Pick ``n_vms`` busy, full-length VMs for *training*.

    Excludes the primary VM and every evaluation VM, so the evaluation VMs
    remain unseen. Same selection rules as the evaluation set.
    """
    exclude = {PRIMARY_VM} | {f"fastStorage/2013-8/{v}.csv" for v in list_vms()}
    rng = np.random.default_rng(seed)
    os.makedirs(TRAIN_VM_DIR, exist_ok=True)
    chosen: list[dict] = []
    with zipfile.ZipFile(ensure_archive()) as archive:
        names = sorted(n for n in archive.namelist() if n.endswith(".csv") and n not in exclude)
        for idx in rng.permutation(len(names)):
            if len(chosen) >= n_vms:
                break
            name = names[idx]
            raw = _parse_vm_csv(archive.read(name).decode("utf-8", "ignore"))
            if len(raw) < MAX_STEPS:
                continue
            raw = raw[:MAX_STEPS]
            if raw[:, 4].mean() < MIN_MEAN_CPU or raw[:, 4].std() < MIN_STD_CPU:
                continue
            vm_id = os.path.splitext(os.path.basename(name))[0]
            np.save(os.path.join(TRAIN_VM_DIR, f"{vm_id}.npy"), to_standard_resources(raw))
            chosen.append({"vm_id": vm_id, "source": name,
                           "mean_cpu": round(float(raw[:, 4].mean()), 2)})
            print(f"  ✓ train VM {vm_id:>5}  mean CPU {chosen[-1]['mean_cpu']:5.1f}%")
    with open(TRAIN_VM_INDEX, "w") as fh:
        json.dump({"seed": seed, "steps_per_vm": MAX_STEPS,
                   "selection": "same rules as evaluation VMs; disjoint from them and from VM 193",
                   "vms": chosen}, fh, indent=2)
    return [vm["vm_id"] for vm in chosen]


def list_train_vms() -> list[str]:
    """IDs of the extra training VMs (empty if not prepared)."""
    if not os.path.exists(TRAIN_VM_INDEX):
        return []
    with open(TRAIN_VM_INDEX) as fh:
        return [vm["vm_id"] for vm in json.load(fh)["vms"]]


def load_train_vm(vm_id: str) -> np.ndarray:
    return np.load(os.path.join(TRAIN_VM_DIR, f"{vm_id}.npy"))


def list_vms() -> list[str]:
    """IDs of the prepared evaluation VMs (empty if not prepared)."""
    if not os.path.exists(VM_INDEX):
        return []
    with open(VM_INDEX) as fh:
        return [vm["vm_id"] for vm in json.load(fh)["vms"]]


def load_vm(vm_id: str) -> np.ndarray:
    """Load one evaluation VM; ``"primary"`` returns the primary trace."""
    if vm_id == "primary":
        return load()
    return np.load(os.path.join(VM_DIR, f"{vm_id}.npy"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--vms", type=int, default=0, help="also prepare N evaluation VMs")
    parser.add_argument("--rebuild", action="store_true", help="rebuild the primary trace")
    parser.add_argument("--train-vms", type=int, default=0, help="also prepare N extra training VMs")
    args = parser.parse_args()

    d = build_primary() if args.rebuild else load()
    print(f"Primary trace: {d.shape[0]} steps × {d.shape[1]} resources")
    for i, name in enumerate(RESOURCE_COLUMNS):
        print(f"  {name:13s} mean {d[:, i].mean():6.2f}  max {d[:, i].max():6.2f}")
    if args.vms:
        print(f"\nPreparing {args.vms} evaluation VMs…")
        ids = prepare_vm_collection(args.vms)
        print(f"Saved {len(ids)} VMs to {VM_DIR}")
    if args.train_vms:
        print(f"\nPreparing {args.train_vms} training VMs (disjoint from evaluation VMs)…")
        ids = prepare_training_pool(args.train_vms)
        print(f"Saved {len(ids)} VMs to {TRAIN_VM_DIR}")
