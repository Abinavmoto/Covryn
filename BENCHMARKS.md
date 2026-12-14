# Benchmarks

This report compares FliterRs 0.1.0 with **FilterPy 1.4.5** on four synthetic, fixed-model linear Kalman filtering workloads. Results were recorded on 14 December 2026. The [raw results](benchmarks/results.json) contain every timing sample, numerical comparison and environment version; the [benchmark source](benchmarks/benchmark.py) defines the workloads and measurement procedure.

## Results

Each workload contains 5,000 sequential observations. Times are median wall times over five repetitions, following one warmup per method. The ratio is the FilterPy median divided by the FliterRs median.

### Batch filtering

Both implementations return posterior means, posterior covariances, predicted means and predicted covariances. FliterRs executes the sequence in one native batch call.

| Workload | State dimensions | Observation dimensions | FilterPy batch | FliterRs batch | Ratio |
| --- | ---: | ---: | ---: | ---: | ---: |
| Scalar | 1 | 1 | 248.83 ms | 10.24 ms | 24.30× |
| 1D position | 2 | 1 | 246.03 ms | 16.09 ms | 15.29× |
| 2D position | 4 | 2 | 242.28 ms | 24.70 ms | 9.81× |
| 3D position | 6 | 3 | 251.31 ms | 50.15 ms | 5.01× |

### Individual Python calls

These workloads call `predict()` and `update()` from a Python loop and store the same four output arrays. The mutable FliterRs Python class reconstructs native state for each call; that overhead is included.

| Workload | FilterPy loop | FliterRs loop | Ratio |
| --- | ---: | ---: | ---: |
| Scalar | 162.44 ms | 126.44 ms | 1.28× |
| 1D position | 215.73 ms | 162.47 ms | 1.33× |
| 2D position | 212.01 ms | 182.42 ms | 1.16× |
| 3D position | 226.78 ms | 206.44 ms | 1.10× |

The per-step sample ranges overlap. These measurements do not establish a consistent per-call advantage.

### Variation and numerical agreement

The benchmark ran on a shared host without exclusive CPU allocation or fixed CPU frequency. Observed batch ranges show substantial variation; the reported ratios describe this run.

| Workload | FilterPy batch range | FliterRs batch range | Maximum absolute output difference |
| --- | ---: | ---: | ---: |
| Scalar | 170.99–731.21 ms | 8.13–42.27 ms | 1.42e-14 |
| 1D position | 174.31–270.61 ms | 9.80–40.44 ms | 2.84e-14 |
| 2D position | 222.08–248.86 ms | 15.28–25.72 ms | 5.68e-14 |
| 3D position | 230.32–384.21 ms | 26.51–71.33 ms | 5.68e-14 |

Before timing, all four output arrays from every method were compared with FilterPy batch output using `rtol=2e-9` and `atol=2e-9`. All comparisons passed. The observed differences are specific to these inputs, not general numerical error bounds.

## Methodology

The scalar workload uses a one-state model. The position workloads use independent constant-velocity axes with a 0.05-second time step. All inputs are deterministic `float64` arrays with seeded Gaussian observation noise, fixed matrices and no missing observations. Each invocation starts from an independent copy of the same initial state and processes one sequence serially.

The timed region includes filter construction, state and model copies, all predict/update operations, Python/native conversion and allocation of all four result arrays. Compilation, imports, input generation, numerical validation and file output are excluded. The FilterPy batch measurement shape conversion is performed inside its timed call; the FliterRs batch API accepts a dense `(T, M)` array.

BLAS thread settings are set to one before importing NumPy and SciPy. Method order rotates between repetitions. Timing uses `time.perf_counter_ns()`, and returned arrays remain materialized through the end of each measurement.

FliterRs uses a Cholesky solve for the Kalman gain; FilterPy uses its existing matrix-inverse implementation. The comparison measures the complete implementations, including their algorithms and Python overhead.

## Environment

| Component | Recorded value |
| --- | --- |
| CPU | Intel Xeon Platinum 8573C |
| Platform | Linux 6.18.64, x86-64, glibc 2.41 |
| Python | 3.12.16 |
| NumPy / SciPy | 2.3.5 / 1.17.0 |
| Reference | Installed `filterpy==1.4.5` |
| FliterRs | `filterpy-rust==0.1.0` |
| Rust | 1.100.1; release profile, thin LTO, one codegen unit |

Python environment and source paths are recorded in [results.json](benchmarks/results.json). Build details are recorded in the [local verification environment](verification/environment.json).

## Reproduction

From the repository root, with `FILTERPY_UPSTREAM_PATH` unset:

```bash
python -m pip install ".[test]"
python benchmarks/benchmark.py --steps 5000 --repeat 5 --warmup 1 --blas-threads 1 --output benchmarks/results.local.json
```

The source installation builds the Rust extension in release mode and installs the pinned FilterPy reference. `FILTERPY_UPSTREAM_PATH` optionally selects a reference checkout; any such run uses a different reference configuration from the published results.

## Scope

These results cover small dense linear filters on one x86-64 Linux host using synthetic observations. They do not measure performance on recorded sensor data, complete tracking or robotics pipelines, GPU inference, large matrices, ARM or microcontrollers. Memory use, energy use and real-time deadlines were not measured. No comparison was made with other Rust filters, Numba, C++ or a custom vectorized implementation.
