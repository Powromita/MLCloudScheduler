# Workload Generation

Documentation for the Bitbrains real-world workload generation system used
for model training, scheduler evaluation, and experimentation.

**File:** `model/workload_generator.py`

---

## Overview

The current workload generator loads contiguous slices from the Bitbrains
GWA-T-12 fastStorage trace and exposes four normalized resource signals:

| Signal          | Range   | Description                              |
| --------------- | ------- | ---------------------------------------- |
| `cpu_usage`     | 0–100%  | Primary compute signal                    |
| `memory_usage`  | 0–100%  | Correlated with CPU (lag ≈ 3, ρ ≈ 0.75)  |
| `network_io`    | 0–100%  | Bursty, proportional to workload          |
| `disk_io`       | 0–100%  | Normalized disk read and write throughput  |

---

## Historical Synthetic Patterns

The synthetic pattern descriptions below document earlier project phases.
The current `generate_multivariate()` entry point supports only
`bitbrains_trace`; it rejects the former synthetic pattern names.

### 1. Gradual (`generate_gradual`)

Linearly increasing workload with Gaussian noise, simulating organic traffic growth.

```
cpu(t) = clip(base + slope × t + N(0, noise_std), 0, 100)
```

| Parameter   | Default | Description                 |
| ----------- | ------- | --------------------------- |
| `steps`     | 200     | Number of time steps         |
| `base`      | 20.0    | Starting workload level      |
| `slope`     | 0.3     | Linear growth rate           |
| `noise_std` | 2.0     | Gaussian noise std deviation |
| `seed`      | 42      | Random seed                  |

### 2. Spike (`generate_spike`)

Stable baseline with a sudden Gaussian burst, simulating flash sales or viral events.

```
spike(t) = height × exp(-0.5 × ((t - spike_at) / (width / 2.5))²)
cpu(t) = clip(base + spike(t) + N(0, noise_std), 0, 100)
```

| Parameter      | Default | Description                    |
| -------------- | ------- | ------------------------------ |
| `steps`        | 200     | Number of time steps            |
| `base`         | 30.0    | Baseline load                   |
| `spike_at`     | 100     | Center of the spike (step)      |
| `spike_height` | 60.0    | Peak amplitude                  |
| `spike_width`  | 20      | Gaussian width parameter        |
| `noise_std`    | 2.0     | Gaussian noise std deviation    |

### 3. Periodic (`generate_periodic`)

Sinusoidal daily traffic cycle, simulating regular business-hour patterns.

```
cpu(t) = clip(base + amplitude × sin(2π × t / period) + N(0, noise_std), 0, 100)
```

| Parameter   | Default | Description                 |
| ----------- | ------- | --------------------------- |
| `steps`     | 200     | Number of time steps         |
| `base`      | 40.0    | Mean workload level          |
| `amplitude` | 25.0    | Oscillation amplitude        |
| `period`    | 50.0    | Period of the cycle          |
| `noise_std` | 2.5     | Gaussian noise std deviation |

### 4. Combined (`generate_combined`)

Mix of gradual trend + periodic cycle + mid-run spike, simulating realistic
complex workload dynamics.

```
trend(t) = 20 + 0.15 × t
cycle(t) = 15 × sin(2π × t / 60)
spike(t) = 35 × exp(-0.5 × ((t - 150) / 10)²)
cpu(t) = clip(trend + cycle + spike + N(0, 2.5), 0, 100)
```

| Parameter | Default |
| --------- | ------- |
| `steps`   | 300     |
| `seed`    | 42      |

---

## Multi-Resource Signal Derivation

### Memory Usage (`derive_memory_usage`)

Memory exhibits temporal lag relative to CPU (approximately 3 steps)
with a Pearson correlation coefficient of approximately 0.75.

```
memory(t) = clip(0.7 × cpu(t-3) + 0.3 × cpu(t) + N(0, 5), 0, 100)
```

**Rationale:** Memory allocation follows compute demand with a delay,
as processes allocate memory after CPU-intensive initialization.

### Network I/O (`derive_network_io`)

Network traffic is proportional to workload but exhibits stochastic
bursty behaviour modelled via a Poisson process.

```
spike_term = Poisson(λ=0.05) × Uniform(15, 40)
network(t) = clip(cpu(t) × 0.9 + spike_term + N(0, 8), 0, 100)
```

**Rationale:** Network bursts are short-lived and unpredictable,
reflecting real-world packet-burst phenomena (e.g., bulk data transfers,
API response storms).

---

## Multivariate Generation

### `generate_multivariate(pattern, steps, seed)`

Generates all four resource signals together.

**Special patterns:**
| Pattern         | Source               |
| --------------- | -------------------- |
| `bitbrains_trace` | Bitbrains GWA-T-12 trace data |

**Returns:** `np.ndarray` of shape `(steps, 4)`

### `generate_multivariate_records(pattern, steps, seed)`

Returns a list of dictionaries suitable for JSON serialization:

```python
[
  {"timestamp": 0, "cpu_usage": 20.5, "memory_usage": 18.3,
   "network_io": 15.7, "workload": 20.5},
  ...
]
```

---

## Real-World Trace Loading

### `generate_from_real_data(source, steps, start_offset)`

Loads pre-processed real cluster traces.

| Parameter      | Type | Description                                            |
| -------------- | ---- | ------------------------------------------------------ |
| `source`       | str  | `"google"`, `"alibaba"`, or `"bitbrains"`              |
| `steps`        | int  | Number of time steps to return                         |
| `start_offset` | int  | Starting index in the loaded data                      |

Supported real-world datasets:
1. **Bitbrains GWA-T-12** (`bitbrains_trace`): CPU, memory, network, and disk metrics sampled at five-minute intervals.
3. **Bitbrains GWA-T-12 Cloud Traces** (`bitbrains_trace`): Business-critical VM workloads hosted on SAN storage (`fastStorage` track) with 11 performance metrics including CPU, Memory, Disk throughput, and Network throughput.

The data files are located in `data/` and are generated by running
the Bitbrains loader (`make download-data` or `python data/bitbrains_loader.py`).

---

## Utility Functions

### `to_dataframe(workload, pattern_name)`

Converts a workload array to a pandas DataFrame.

- **1-D input:** Columns: `time_step, workload, pattern`
- **2-D input:** Columns: `time_step, cpu_usage, memory_usage, network_io, pattern`

### `generate(pattern, steps, seed)`

High-level entry point returning CPU-only signal (backward compatible).

---

## Usage Examples

```python
from model.workload_generator import (
    generate_multivariate,
    generate_multivariate_records,
    generate,
    to_dataframe,
)

# Generate a multivariate workload
data = generate_multivariate("spike", steps=200, seed=42)
# data.shape → (200, 4)

# Generate as records for JSON API
records = generate_multivariate_records("combined", steps=100, seed=1)
# records[0] → {"timestamp": 0, "cpu_usage": ..., ...}

# Generate single-signal (backward compatible)
cpu_only = generate("periodic", steps=150, seed=10)
# cpu_only.shape → (150,)

# Convert to DataFrame
df = to_dataframe(data, "spike")
# df.columns → ["time_step", "cpu_usage", "memory_usage", "network_io", "pattern"]
```
