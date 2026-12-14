# FliterRs

**Kalman filtering in Rust, with NumPy bindings.**

[![CI](https://github.com/Abinavmoto/FliterRs/actions/workflows/ci.yml/badge.svg)](https://github.com/Abinavmoto/FliterRs/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[Documentation](docs/README.md) · [API reference](docs/API.md) · [Benchmarks](BENCHMARKS.md) · [Examples](examples)

FliterRs implements linear Kalman filtering and Rauch–Tung–Striebel smoothing for dense `f64` systems. It provides a native Rust API and a NumPy-based Python interface with a documented subset of [FilterPy 1.4.5](https://pypi.org/project/filterpy/1.4.5/) semantics.

The batch API processes complete measurement sequences in Rust. Typical workloads include trajectory estimation, recorded sensor data and repeated small-matrix filtering. Version **0.1.0** is an alpha release.

## Features

- Linear prediction and measurement updates, control inputs and fading-memory covariance scaling.
- Fixed-model batch filtering with missing observations and configurable update order.
- Fixed-model RTS smoothing and discrete white-noise covariance helpers.
- State and covariance histories, residuals, Kalman gain, likelihood and Mahalanobis diagnostics.
- Cholesky solves, Joseph-form covariance updates and explicit numerical errors.
- Native Rust use without Python; optional Python bindings built with PyO3 and maturin.

## Installation

### Python

Prebuilt **CPython 3.12** wheels are available from successful [CI runs](https://github.com/Abinavmoto/FliterRs/actions/workflows/ci.yml) for Linux x86-64, Windows x86-64 and macOS Apple Silicon. See [Installation](docs/INSTALLATION.md) for platform requirements and download instructions.

To build from source, install Rust and the platform's native build tools, then run in a Python virtual environment:

```bash
git clone https://github.com/Abinavmoto/FliterRs.git
cd FliterRs
python -m pip install .
```

The Python runtime requires NumPy. FilterPy is a test dependency. Distribution currently uses source builds and CI wheels; this project has no PyPI or crates.io release.

### Rust

Add the Git dependency to `Cargo.toml`:

```toml
[dependencies]
filterpy-rust-core = { git = "https://github.com/Abinavmoto/FliterRs.git" }
nalgebra = "=0.34.1"
```

The crate declares Rust **1.87** as its minimum version and has no default features. See the [Rust API guide](docs/API.md#native-rust) and [tracking example](examples/tracking.rs).

## Quick start

Estimate position and velocity from a sequence of scalar position measurements:

```python
import numpy as np
from filterpy_rust import KalmanFilter, Q_discrete_white_noise

kf = KalmanFilter(dim_x=2, dim_z=1)
kf.x = np.array([[0.0], [1.0]])       # position, velocity
kf.P = np.eye(2) * 10.0
kf.F = np.array([[1.0, 1.0], [0.0, 1.0]])
kf.H = np.array([[1.0, 0.0]])
kf.Q = Q_discrete_white_noise(dim=2, dt=1.0, var=0.01)
kf.R = np.array([[0.25]])

# None skips the measurement update while retaining the prediction.
measurements = [0.9, 2.2, None, 4.1, 4.8]
states, covariances, predicted_states, predicted_covariances = (
    kf.batch_filter(measurements)
)

print(states[:, 0, 0])  # estimated positions
print(states[:, 1, 0])  # estimated velocities
```

For incremental processing, call `kf.predict()` followed by `kf.update(measurement)`. The module-level `batch_filter` function accepts explicit model matrices. See the [API reference](docs/API.md) for signatures, shapes, controls and smoothing.

## Performance

The following results compare complete batch calls against FilterPy 1.4.5. Each call processes **5,000 observations** and returns all four state/covariance arrays. Values are median wall times from five repetitions after warmup.

| Workload | State / measurement dimensions | FilterPy | FliterRs | Speedup |
| --- | --- | ---: | ---: | ---: |
| Scalar | 1 / 1 | 248.83 ms | 10.24 ms | 24.30× |
| 1D position and velocity | 2 / 1 | 246.03 ms | 16.09 ms | 15.29× |
| 2D position and velocity | 4 / 2 | 242.28 ms | 24.70 ms | 9.81× |
| 3D position and velocity | 6 / 3 | 251.31 ms | 50.15 ms | 5.01× |

Measured on a shared Linux x86-64 host with an Intel Xeon Platinum 8573C, Python 3.12, one BLAS thread and a release-mode Rust build. Timing includes construction, input conversion and output allocation. These measurements cover synthetic small-state batch workloads; per-step Python calls showed overlapping timing ranges. Full methodology, variation, environment versions and raw data are in [Benchmarks](BENCHMARKS.md).

## Compatibility

The Python package is imported as `filterpy_rust`. Supported operations are checked against FilterPy **1.4.5** using numerical tolerances. Batch models are fixed; Python incremental calls accept per-call matrix overrides. RTS smoothing requires a fixed, uncontrolled model with `alpha=1`.

Version 0.1.0 implements linear filters. EKF, UKF, particle filters, time-varying batch models and embedded `no_std` support are outside its current API. See [Compatibility](docs/COMPATIBILITY.md) for numerical requirements, supported shapes and behavioral differences.

## Development

```bash
python -m pip install ".[test]"
python -m unittest discover -s tests -v
cargo test --locked --no-default-features
cargo fmt --all --check
cargo clippy --locked --all-targets --features python -- -D warnings
```

CI runs the numerical suite and native checks on Linux, Windows and macOS, then installs and verifies each built wheel before upload. Test coverage and recorded runs are documented in [Verification](verification/README.md).

Runnable examples:

```bash
python examples/tracking_demo.py
cargo run --locked --release --example tracking
```

The [dataset guide](docs/DATASETS.md) describes measurement formats and real-data evaluation. Issues and bug reports can be filed in [GitHub Issues](https://github.com/Abinavmoto/FliterRs/issues).

## License

[MIT](LICENSE). FilterPy is authored by Roger R. Labbe Jr.; upstream attribution and dependency notices are retained in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The reference revision and package version are recorded in [upstream.lock.json](upstream.lock.json).

