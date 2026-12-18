<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="browser/identity/covryn-lockup-night.svg">
    <img alt="Covryn" width="258" height="60" src="browser/identity/covryn-lockup-light.svg">
  </picture>
</h1>

**Streaming state estimation and object tracking in Rust and Python.**

[![CI](https://github.com/Abinavmoto/Covryn/actions/workflows/ci.yml/badge.svg)](https://github.com/Abinavmoto/Covryn/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[Documentation](docs/README.md) · [API reference](docs/API.md) · [Benchmarks](BENCHMARKS.md) · [Examples](examples) · [Naming and compatibility](docs/NAMING.md)

Covryn, formerly FliterRs, implements linear Kalman filtering and Rauch–Tung–Striebel smoothing for dense `f64` systems. It provides a persistent streaming API, an optional detector-independent object tracker, and a NumPy interface with a documented subset of [FilterPy 1.4.5](https://pypi.org/project/filterpy/1.4.5/) semantics.

Use it to estimate trajectories, process timestamped sensor readings, or associate bounding boxes from an existing detector. The batch API processes complete measurement sequences in Rust. The project is alpha software; current development changes are listed in the [changelog](CHANGELOG.md).

[**Read the whitepaper · What is Covryn?**](https://abinavmoto.github.io/Covryn/whitepaper.html)
Follow one carton behind a conveyor guard. See why a second sighting can
change a production count, why the project began with noisy sensor readings,
and where motion alone fails to preserve an ID.

## Try object detection and tracking

[**Open the browser demo**](https://abinavmoto.github.io/Covryn/) · [Python connector](examples/connectors/README.md) · [Measured results](benchmarks/detection/README.md) · [Browser build](browser/README.md)

Try the **Cups** image with YOLOX-Nano and NanoDet. Open a short video or
enable the webcam to add Covryn track IDs, then export the detections as
JSONL for replay. The browser runs detection and the Rust tracker locally.
No signup, API key or GPU server is required. Python video and inference
dependencies are optional.

**[Can color prevent an ID swap?](https://abinavmoto.github.io/Covryn/crossing.html)**
Compare motion with optional color samples on the same boxes. Jump to
frame 10, then try **Swapped colors** to see the opposite result.
[Measurements and limitations](benchmarks/detection/appearance.md).

**The two-cup challenge.** Wait until both cups have confirmed IDs in the
webcam view, then slide them past each other. Did either ID change? Stop
and export a trace. [Report the first affected frame](https://github.com/Abinavmoto/Covryn/issues/new)
with the original and new IDs, model and browser. Keep private footage off
GitHub. The [interactive replay](https://abinavmoto.github.io/Covryn/replay.html)
lets you inspect a known ID swap without a camera.

**Count a crossing.** With Covryn installed, run
`python -m examples.connectors.count --demo` from the repository root.
A synthetic cup crosses the line once in each direction. The
[directional counting guide](examples/connectors/COUNTING.md) shows how
to replay a browser export and inspect both observations behind each event.

[![YOLOX-Nano detecting buses, motorcycles and people in the Covryn browser demo](browser/demo.jpg)](https://abinavmoto.github.io/Covryn/)

[London by spacedust2019](https://www.flickr.com/photos/ruben9/1313155495),
[CC BY 2.0](https://creativecommons.org/licenses/by/2.0/), with detection overlay.
The screenshot shows model predictions. A single bus can receive overlapping boxes.

## Features

- Linear prediction and measurement updates, control inputs and fading-memory covariance scaling.
- Persistent native state with explicit model updates for irregular measurement intervals.
- Caller-owned NumPy output buffers for streaming state and covariance reuse.
- Nonmutating innovation scoring and optional gated updates with explicit outcomes.
- Timestamped scalar sensor estimation with freshness diagnostics and opt-in, auditable reacquisition.
- Optional class-compatible bounding-box association, local track IDs, confirmation and expiry.
- Opt-in confidence-based association, low-confidence track maintenance and bounded lost-track recovery.
- Optional Gaussian-likelihood association costs and exact detection-row to track-ID records.
- Fixed-model batch filtering with missing observations and configurable update order.
- Fixed-model RTS smoothing and discrete/continuous white-noise covariance helpers.
- State and covariance histories, residuals, Kalman gain, likelihood and Mahalanobis diagnostics.
- Cholesky solves, Joseph-form covariance updates and explicit numerical errors.
- Native Rust use without Python; optional Python bindings built with PyO3 and maturin.

## Installation

### Python

Prebuilt **CPython 3.12** wheels are available from successful [CI runs](https://github.com/Abinavmoto/Covryn/actions/workflows/ci.yml) for Linux x86-64, Windows x86-64 and macOS Apple Silicon. See [Installation](docs/INSTALLATION.md) for platform requirements and download instructions.

To build from source, install Rust and the platform's native build tools, then run in a Python virtual environment:

```bash
git clone https://github.com/Abinavmoto/Covryn.git
cd Covryn
python -m pip install .
```

Import the library as `covryn`. The existing `filterpy_rust` namespace remains supported and exposes the same classes and functions. Both namespaces are included in the `filterpy-rust` distribution; no second installation is needed.

The Python runtime requires NumPy. FilterPy is a test dependency. Distribution currently uses source builds and CI wheels; this project has no PyPI or crates.io release. See [Naming and compatibility](docs/NAMING.md) for the package identifiers retained during the transition.

### Rust

Add the Git dependency to `Cargo.toml`:

```toml
[dependencies]
covryn = { package = "filterpy-rust-core", git = "https://github.com/Abinavmoto/Covryn.git" }
nalgebra = "=0.34.1"
```

This dependency alias enables `use covryn::KalmanFilter;`. The Cargo package remains `filterpy-rust-core`, so existing dependency declarations and `filterpy_rust_core` imports continue to work. The repository is `Abinavmoto/Covryn`.

The crate declares Rust **1.87** as its minimum version and has no default features. See the [Rust API guide](docs/API.md#native-rust) and [tracking example](examples/tracking.rs).

Enable `features = ["tracking"]` on the Git dependency to use the native multi-object tracker. This feature adds no dependencies. Standard Python wheels include tracking. The library does not require detector weights, a video decoder, a GPU runtime or an industrial protocol client.

## Object tracking from detections

```python
from covryn import MultiObjectTracker, TwoStageConfig

tracker = MultiObjectTracker(
    max_tracks=64,
    max_detections=64,
    max_age_s=1.0,
    two_stage=TwoStageConfig(max_lost_age_s=3.0),
)

# Boxes are [x_min, y_min, x_max, y_max] from an existing detector.
tracker.update(0.0, [[10, 20, 30, 60]], scores=[0.9], class_ids=[0])
tracks = tracker.update(0.1, [[11, 20, 31, 60]], scores=[0.92], class_ids=[0])
for track in tracks:
    print(track.id, track.bbox, track.confirmed, track.observed)

# A weaker detection can maintain an already confirmed active track.
tracker.update(0.2, [[12, 20, 32, 60]], scores=[0.35], class_ids=[0])

# An empty frame predicts surviving tracks; it does not invent observations.
predictions = tracker.update(0.3, [])
```

The tracker combines a motion/size model, class-compatible innovation gating and global assignment. Confidence-based association is opt-in: high-confidence detections match first, and low-confidence detections can maintain confirmed active tracks. Confirmed lost tracks can retain their IDs through a bounded gap when a new high-confidence detection also passes motion, class and predicted-box overlap checks. Omitting `two_stage` preserves the existing single-stage behavior.

Tentative, predicted and retained lost tracks are explicit, and association diagnostics report recovery decisions. Motion-only association cannot guarantee real-world identity through crossings or prolonged occlusions. See the [tracking guide](docs/MULTI_OBJECT_TRACKING.md) for the input contract, tuning, capacity limits and JSONL replay.

For uncertain predictions competing with recently observed tracks, opt in with
`association_metric="gaussian_likelihood"`. This ranks eligible pairs using both
innovation distance and covariance volume; the default remains NIS-only ranking.
Both policies keep the same motion gate and maximize valid match count first.
The [association comparison](examples/association_policy.py) records a synthetic
stale-track failure, controls and limits; it is not a real-camera accuracy result.

Use `tracker.associations()` to join original detection rows to their assigned
track IDs, including births and reactivations. This avoids matching the detector
boxes to the filtered output a second time. The [counter](examples/connectors/count.py)
uses these exact associations to produce directional events. See the
[contributor guide](docs/CONTRIBUTOR_TRACKING_TASKS.md) for the stream
contract, labeling protocol and proposed dwell-time extension.

## Batch estimation

Estimate position and velocity from a sequence of scalar position measurements:

```python
import numpy as np
from covryn import KalmanFilter, Q_discrete_white_noise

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

For ongoing streams, use [`StreamingKalmanFilter`](docs/STREAMING.md), which keeps state in Rust and returns snapshots on request. Its `update_into` and `copy_state_into` methods write to reusable NumPy `float64` state/covariance buffers. Prediction remains explicit, and rejected measurements retain the current estimate. The [IIoT guide](docs/IIOT.md) demonstrates timestamped pressure measurements, missing readings, optional outlier gating and the tradeoff between noise and response delay.

### Timestamped scalar sensors

`ScalarSensorFilter` models one signal with `F=H=1` and `Q=q*dt`. It exposes
the ages of the latest reading, accepted correction and incorporated observation.
Gating and recovery are optional; missing prefixes have no estimate.

```python
from covryn import ScalarSensorFilter

sensor = ScalarSensorFilter(
    process_variance_rate=0.02,  # kPa²/s
    measurement_variance=0.04,   # kPa²
    stale_after_s=2.0,
)
sensor.observe(0.0, 50.0)
result = sensor.observe(0.1, 50.2)
print(result.estimate, result.health.freshness)
print(sensor.health_at(3.0).freshness)  # read-only event-time query
```

An explicit `ReacquisitionPolicy` can reinitialize the scalar estimate after a
confirmed sequence of consistent rejected readings. The original rejection and
NIS remain visible beside the recovery action. See [Sensor streams](docs/SENSOR_STREAMS.md)
for policy limits, audit fields and the runnable recovery example. A sustained
sensor bias can satisfy the same rule as a process change.

### Real industrial sensor evaluation

The [SKAB evaluation](docs/IIOT_SKAB.md) replays pressure, motor-temperature and
flow measurements from a real water-circulation testbed. It compares persistence,
a time-aware EMA, ordinary Kalman filtering and optional gating on a declared
calibration/evaluation split. Downloaded data remains external to the library.

The report includes overlapping-record exclusions, ambiguous annotation handling,
causal forecast errors, controlled-corruption recovery and same-equation runtime
comparisons. It shows both useful behavior and failures: ordinary filtering is
competitive with EMA, while a fixed gate can substantially delay process changes.
These are recorded-observation results, not clean-state accuracy or fault diagnosis.

## Performance

The [current optimization report](docs/PERFORMANCE_OPTIMIZATION.md) compares
this development implementation with the previous PR revision. Common native
ordinary predict/update cases improved by **1.68–4.88×** in the recorded run.
The generic `(9,3)` case measured **10–18% slower**; the result is specific to
small specialized configurations, not every valid matrix size. The report also
includes Python output-buffer timings, OpenCV CV_64F, allocation counts, raw
samples and source/build hashes. These are shared-host component measurements.

The following **historical 0.1.0 baseline** was recorded under the FliterRs name, before the streaming/tracking milestone and current optimization work. It compares complete batch calls against FilterPy 1.4.5. Each call processes **5,000 observations** and returns all four state/covariance arrays. Values are median wall times from five repetitions after warmup; the recorded values are retained unchanged.

| Workload | State / measurement dimensions | FilterPy | FliterRs baseline | Speedup |
| --- | --- | ---: | ---: | ---: |
| Scalar | 1 / 1 | 248.83 ms | 10.24 ms | 24.30× |
| 1D position and velocity | 2 / 1 | 246.03 ms | 16.09 ms | 15.29× |
| 2D position and velocity | 4 / 2 | 242.28 ms | 24.70 ms | 9.81× |
| 3D position and velocity | 6 / 3 | 251.31 ms | 50.15 ms | 5.01× |

Measured on a shared Linux x86-64 host with an Intel Xeon Platinum 8573C, Python 3.12, one BLAS thread and a release-mode Rust build. Timing includes construction, input conversion and output allocation. These measurements cover synthetic small-state batch workloads; per-step Python calls showed overlapping timing ranges. Full methodology, variation, environment versions and raw data are in [Benchmarks](BENCHMARKS.md).

### Historical streaming and tracking measurements

The separate streaming baseline predates the current optimization work. It uses 5,000 online observations, state/covariance output at each step, one warmup and seven repetitions. The persistent API took **3.07–6.44× less time than FilterPy 1.4.5** across six fixed/variable-timestep workloads on the measured host. OpenCV CV_64F was faster in the 3D variable-timestep case; all cases and raw samples are retained in [Benchmarks](BENCHMARKS.md#persistent-streaming-api-development-measurements).

Native single-stage tracking median update times were **0.078 ms for 16 tracks, 0.645 ms for 64 tracks, and 1.882 ms for 128 tracks** in a separated synthetic scene. The update includes association and filtering. These historical measurements do not characterize the new two-stage mode. They are component measurements; crowded scenes, detector inference and complete camera pipelines require separate evaluation.

## Compatibility

The preferred Python namespace is `covryn`; `filterpy_rust` and its public submodules remain supported with identical class and function objects. Distribution and Cargo identifiers remain unchanged; [Naming and compatibility](docs/NAMING.md) documents the mapping.

The documented subset is based on FilterPy **1.4.5**; CI also checks it against **2.0.0**, using numerical tolerances. This does not imply support for every feature in either release. Published performance comparisons retain their stated reference version. Batch models are fixed; Python incremental calls accept per-call matrix overrides. RTS smoothing requires a fixed, uncontrolled model with `alpha=1`.

Version 0.1.0 implements linear filters. EKF, UKF, particle filters, time-varying batch models and embedded `no_std` support are outside its current API. See [Compatibility](docs/COMPATIBILITY.md) for numerical requirements, supported shapes and behavioral differences.

## Development

```bash
python -m pip install ".[test]"
python -m unittest discover -s tests -v
cargo test --locked --no-default-features
cargo test --locked --features tracking
cargo fmt --all --check
cargo clippy --locked --all-targets --features python,tracking -- -D warnings
```

CI runs the numerical suite and native checks on Linux, Windows and macOS, then installs and verifies each built wheel before upload. Test coverage and recorded runs are documented in [Verification](verification/README.md).

Runnable examples:

```bash
python examples/tracking_demo.py
python examples/multi_object_tracking.py
python examples/association_policy.py
python examples/detection_stream.py
python examples/iiot_sensor_stream.py
python examples/iiot_recovery.py
cargo run --locked --release --example tracking
cargo run --locked --release --features tracking --example multi_object_tracking
```

The [dataset guide](docs/DATASETS.md) describes measurement formats and real-data evaluation. See [Contributing](CONTRIBUTING.md) for numerical and performance reports. Issues and bug reports can be filed in [GitHub Issues](https://github.com/Abinavmoto/Covryn/issues).

## License

[MIT](LICENSE). FilterPy is authored by Roger R. Labbe Jr.; upstream attribution and dependency notices are retained in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). The reference revision and package version are recorded in [upstream.lock.json](upstream.lock.json).

