# FliterRs

**An experimental Rust port of FilterPy's linear Kalman-filter workflow, with a NumPy-friendly Python interface.**

[Repository](https://github.com/Abinavmoto/FliterRs) · [Measured benchmarks](BENCHMARKS.md) · [Compatibility](docs/COMPATIBILITY.md)

[![Verify and build wheels](https://github.com/Abinavmoto/FliterRs/actions/workflows/ci.yml/badge.svg)](https://github.com/Abinavmoto/FliterRs/actions/workflows/ci.yml)

The project targets repeated, small dense estimation problems: object tracking, sensor-data replay and related workloads. The batch path validates a model once and runs the sequence in Rust. Python users keep NumPy inputs and receive the same four output arrays as the supported FilterPy batch workflow.

Version 0.1.0 is a bounded implementation: **not a complete FilterPy clone, a general drop-in replacement, or a validated hardware-control component**. See [the exact compatibility contract](docs/COMPATIBILITY.md).

## Why this upstream

[FilterPy](https://github.com/rlabbe/filterpy) had approximately 3,900 GitHub stars and 686 forks when checked on 14 December 2026. SORT requires it and Norfair imports its Kalman filter. The upstream author explicitly describes the performance cost of Python/NumPy operations on small matrices. These are useful selection signals; stars alone do not establish active installations or customer demand.

The opportunity is compatibility, measurable performance and convenient Python packaging. Existing Rust implementations include `filter-rs`, `kalmanfilt`, `smelly` and `minikalman`. This project does not claim to be the first Rust Kalman filter or to outperform those libraries. The [selection report](docs/SELECTION.md) records alternatives and evidence.

## Implemented

- Linear `predict` and `update`, optional control input, and Python per-call matrix overrides.
- Fixed-model native batch filtering, both update orders, and missing observations.
- Fixed-model, uncontrolled RTS smoothing for trajectories filtered with alpha=1.
- Discrete white-noise covariance, dimensions 2/3/4 and both state orderings.
- Residual, gain, innovation covariance, prior/posterior snapshots, likelihood and Mahalanobis diagnostics.
- Model/input validation, explicit numerical errors and transactional state changes.
- Rust/Python examples, independent parity tests and reproducible benchmarks.

The Rust core uses `f64`, nalgebra, a Cholesky solve and the Joseph covariance update. The batch function owns its inputs before releasing the Python interpreter. It does not claim zero-copy operation or allocation-free execution.

## Install a prebuilt Python wheel

The [verify workflow](https://github.com/Abinavmoto/FliterRs/actions/workflows/ci.yml) builds CPython 3.12 wheels for Linux x86-64, Windows x86-64 and macOS Apple Silicon. Every uploaded wheel passes an isolated import/smoke check, 27 Python numerical tests and the native Rust checks on its runner. Linux wheels use manylinux 2.28 for glibc-based systems with glibc 2.28 or newer.

Open a successful run for the commit you want, download its matching `wheel-cp312-...` artifact, and extract the ZIP. In a Python 3.12 virtual environment, install the extracted `.whl` file with `python -m pip install <wheel-file>`. This route does not require a Rust compiler. See [the installation guide](docs/INSTALLATION.md) for exact platform selection and commands. GitHub requires sign-in to download workflow artifacts; artifacts expire after 90 days.

## Build and use from Python source

Install a Rust toolchain and Python 3.10 or newer. From the extracted project directory, preferably in a virtual environment:

```bash
python -m pip install ".[test]"
python -m unittest discover -s tests -v
python examples/tracking_demo.py
```

The test extra installs the pinned oracle `filterpy==1.4.5`. Runtime users require NumPy, without FilterPy/SciPy/matplotlib. The example uses matplotlib for its plot when available.

This source package has not been published to PyPI or crates.io. Do not assume a registry package of the same name is this source.

```python
import numpy as np
from filterpy_rust import KalmanFilter, Q_discrete_white_noise

kf = KalmanFilter(dim_x=2, dim_z=1)
kf.x = np.array([[0.0], [1.0]])
kf.P = np.eye(2) * 10.0
kf.F = np.array([[1.0, 1.0], [0.0, 1.0]])
kf.H = np.array([[1.0, 0.0]])
kf.Q = Q_discrete_white_noise(2, dt=1.0, var=0.01)
kf.R = np.array([[0.25]])
means, covs, predicted_means, predicted_covs = kf.batch_filter(
    [0.9, 2.2, None, 4.1, 4.8]
)
print(means[:, :, 0])  # estimated position and velocity
```

For a stateless native batch, use `batch_filter(zs, x=x, P=P, F=F, Q=Q, H=H, R=R)`. This keyword-only fixed-model signature differs from FilterPy's module-level function. See `examples/tracking_demo.py` for two-dimensional tracking and smoothing.

## Use directly from Rust

```bash
cargo test --locked --no-default-features
cargo run --locked --release --example tracking
```

The library exports `KalmanFilter`, `BatchResult`, `SmootherResult`, `FilterError`, `rts_smoother` and `q_discrete_white_noise`. Rust model matrices remain fixed after construction. See `examples/tracking.rs` for a runnable example.

## Correctness and performance

The independent oracle is **FilterPy 1.4.5**, not a Python restatement of the Rust code. Tests compare state/covariance trajectories, priors/posteriors, gain/residuals, likelihood, noise helpers and RTS results. They exercise missing data, invalid models, singular innovation and failure atomicity. Seeded random cases use numerical tolerances because factorization differs from FilterPy's explicit inverse.

```bash
python benchmarks/benchmark.py --steps 5000 --repeat 5 \
  --output benchmarks/results.json
```

The benchmark checks all four output arrays before timing. It includes construction, copying, Python/native calls and output materialization; fixes BLAS threads; rotates method order; and records every timing sample and environment details. Batch and Python-per-step paths are reported separately. Results are in [BENCHMARKS.md](BENCHMARKS.md) and `benchmarks/results.json`.

No result here establishes a speedup for a whole robot, camera pipeline, neural model, large matrices, ARM board or microcontroller. No performance advantage over optimized Rust or Numba alternatives has been established.

## Reproducibility and provenance

The upstream repository was cloned at commit `5df4e095fac07684a05c495bd72d3424f7c68c9c`. The behavioral oracle is released package 1.4.5; development code is not silently substituted. `upstream.lock.json` records both, and Cargo.lock records native dependencies. An explicit `FILTERPY_UPSTREAM_PATH` can select another oracle; benchmark metadata records its path/revision.

Linux, macOS and Windows source-install checks passed for commit `1ca4813` in [run 49214293022](https://github.com/Abinavmoto/FliterRs/actions/runs/49214293022). The current workflow also builds, installs and tests the actual platform wheel before uploading it. The [Actions page](https://github.com/Abinavmoto/FliterRs/actions/workflows/ci.yml) records the outcome for each commit; the [verification report](verification/README.md) separates that evidence from local benchmark results.

## Next evidence to collect

1. Measure this API in a real tracking or sensor-replay application, including the whole pipeline.
2. Compare with vectorized/Numba baselines and existing Rust filters before extending the implementation.
3. Extend wheel coverage to other Python versions, Intel Macs and Linux ARM64 when requested.
4. Add compatibility requested by users: time-varying batch models, EKF/UKF or fixed-size buffers, based on actual needs.

A measured speed advantage is useful engineering evidence, not a standalone business model.

## License and credit

MIT. FilterPy is authored by Roger R. Labbe Jr.; its notice is retained in [LICENSE](LICENSE) and [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). This independent implementation is not endorsed by the upstream project.

