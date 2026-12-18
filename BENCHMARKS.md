# Benchmarks

This report retains historical results and links the current Covryn
engineering measurements separately. Workloads and output contracts differ;
their timing ratios must not be combined.

## Object detection and tracking

The [identity comparison](benchmarks/mot/IDENTITY.md) uses the same source
detections and TrackEval settings as the earlier video experiments.
Shared motion reduced ID switches from 581 to 442 on scored MOT17, and
dense tracking reduced them from 8,835 to 3,658 on equal-weight MOT20.
Each profile improved recall on every video relative to its Covryn baseline.
OC-SORT recorded 463 and 4,541 switches respectively, with fewer false
positives on both datasets. These are training-split results.

The [observation support experiment](benchmarks/mot/EVIDENCE.md)
tests whether a questionable box can be withheld while its track stays
alive. It measures interruptions separately from ID switches and includes
two detector transfer checks. The experimental policies remain outside
the library.

The [zero-lookahead trials](benchmarks/mot/trials/README.md) compare
risk scoring, adaptive motion and image boundary constraints. Combining
them reduced false positives on all 11 primary videos, but increased
interruptions and missed the OC-SORT target. A [synthetic conveyor
experiment](benchmarks/mot/trials/ENCODER.md) tests sensor timing and
belt motion separately.

The [selective visual verification study](benchmarks/mot/visual/README.md)
uses 8,527 real frames. A three-model vote gave 810 false positives
and 374 ID switches on MOT17 FRCNN against OC-SORT's 879 and 463.
It lost 1,685 matches versus merged Covryn and interrupted more tracks
on every scene. This exploratory result uses extra image evidence and
does not meet the release criteria.

### Earlier video profiles

The [opt-in video profile](benchmarks/mot/VIDEO.md) reached 48.20 HOTA,
49.37 MOTA and 56.35 IDF1 with 581 ID switches on the same seven MOT17
videos. These videos informed the settings. The report includes intermediate
configurations, alternate detector inputs and a separate check on all four MOT20
training videos. With the supplied binary scores, the profile matched only
3.60% of evaluated MOT20 boxes at the CLEAR threshold. Giving each box equal
weight raised recall to 52.64% and HOTA from 10.69 to 37.66. False positives
and switches increased. The [score and recovery experiments](benchmarks/mot/ROBUSTNESS.md)
include both the gains and the costs of each option.

### Original v0.1.0 comparison

The [MOT17 comparison](benchmarks/mot/README.md) replays the same 67,639
public Faster R-CNN detections through each tracker. It covers all seven
training sequences. ByteTrack led on HOTA, MOTA and IDF1. Standard OC-SORT
had the fewest switches.

| Tracker | HOTA ↑ | MOTA ↑ | IDF1 ↑ | ID switches ↓ |
| --- | ---: | ---: | ---: | ---: |
| Covryn 0.1.0 | 38.10 | 39.88 | 43.93 | 925 |
| ByteTrack | 47.42 | 49.42 | 55.28 | 625 |
| OC-SORT | 46.97 | 48.06 | 54.40 | 463 |
| OC-SORT with BYTE enabled | 47.31 | 48.28 | 54.61 | 491 |

These are local TrackEval scores for pedestrians. The [full results](benchmarks/mot/results.json)
include each sequence, tracker settings and hashes. Conveyor event accuracy
requires independently labelled crossings.

The [CPU detector comparison](benchmarks/detection/README.md) includes
32 labeled COCO validation images, two detectors, two runtimes and a 120-frame
video timing run per detector. The [synthetic continuity check](benchmarks/detection/occlusion.md)
isolates missed observations and a difficult crossing. See the
[browser demo](https://abinavmoto.github.io/Covryn/) to test your own inputs.

## Current optimization and tracking measurements

The [core and boundary report](docs/PERFORMANCE_OPTIMIZATION.md) compares the
current implementation with commit `37949a24a33bc919b6e777549808367a3ccd3d33`.
Common native ordinary predict/update cases improved by 1.68–4.88× in the
recorded run. The generic `(9,3)` fallback measured approximately 10–18% slower,
so the optimization does not establish a general-dimension speedup.

The Python comparison includes identical state/covariance histories for
persistent state, caller-owned buffers, FilterPy 1.4.5 and OpenCV CV_64F:

| Workload | Previous API before | Same API after | Output buffers after | OpenCV CV_64F after | FilterPy after |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1D fixed interval | 27.63 ms | 21.24 ms | 17.70 ms | 44.97 ms | 175.45 ms |
| 1D variable interval | 48.44 ms | 27.89 ms | 24.64 ms | 42.52 ms | 128.37 ms |
| 2D fixed interval | 31.98 ms | 22.20 ms | 19.42 ms | 46.60 ms | 160.89 ms |
| 2D variable interval | 49.56 ms | 34.79 ms | 32.69 ms | 62.99 ms | 173.64 ms |
| 3D fixed interval | 32.84 ms | 23.30 ms | 20.45 ms | 48.01 ms | 149.92 ms |
| 3D variable interval | 53.56 ms | 46.30 ms | 42.65 ms | 53.28 ms | 162.18 ms |

Each row represents 5,000 observations, one warmup and seven repetitions. These
are shared-host medians with CPU affinity `[0]`; unchanged reference timings also
varied across the sequential baseline/candidate runs. See the
[protocol and limitations](docs/PERFORMANCE_OPTIMIZATION.md),
[native raw records](benchmarks/optimization/README.md), and
[Python raw comparison](benchmarks/optimization/streaming_comparison.json).

The [confidence-tracking replay](docs/MULTI_OBJECT_TRACKING.md#reproducible-confidence-policy-comparison)
compares single-stage and two-stage policies on the same numerical detections.
Its [raw results](benchmarks/two_stage_tracking_results.json) describe ID retention,
weak observations and clutter. This is a synthetic behavioral regression,
with ambiguous crossings unscored; it is not a camera accuracy or runtime result.

The following sections preserve the original FliterRs 0.1.0 results and their
stated environments. The [historical raw results](benchmarks/results.json) remain
unchanged.

## Historical batch and mutable-interface results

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

## Persistent streaming API: development measurements

These measurements were recorded on 14 December 2026 from the development source identified by the file and installed-module SHA-256 manifests in [streaming_results.json](benchmarks/streaming_results.json). The recorded base commit precedes the uncommitted implementation; it is not presented as the measured source. The [benchmark](benchmarks/streaming.py) requires FilterPy 1.4.5 and checks the state and covariance from every engine before timing.

Each case processes 5,000 observations in one stream. Values below are median elapsed times over seven randomized-order repetitions after warmup. Every method writes the same state and covariance histories.

| Workload | State / observation dimensions | FilterPy | Mutable facade | Persistent API | OpenCV CV_64F | FilterPy / persistent |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1d fixed dt | 2 / 1 | 147.43 ms | 116.92 ms | 22.88 ms | 43.19 ms | 6.44× |
| 1d variable dt | 2 / 1 | 156.08 ms | 114.48 ms | 39.74 ms | 46.30 ms | 3.93× |
| 2d fixed dt | 4 / 2 | 132.44 ms | 100.14 ms | 23.23 ms | 37.81 ms | 5.70× |
| 2d variable dt | 4 / 2 | 143.79 ms | 123.27 ms | 36.07 ms | 41.35 ms | 3.99× |
| 3d fixed dt | 6 / 3 | 162.18 ms | 138.63 ms | 32.94 ms | 53.70 ms | 4.92× |
| 3d variable dt | 6 / 3 | 157.57 ms | 155.30 ms | 51.39 ms | 49.35 ms | 3.07× |

The persistent API was faster than FilterPy on these six workloads. OpenCV was faster than the persistent API in the 3D variable-timestep case. The implementations have different validation, diagnostic and covariance-update behavior; these results compare the stated shared output contract, not language speed in isolation.

### Streaming protocol and variation

- Timed: prediction, correction, required conversions, explicit model setters for variable time steps, and state/covariance history writes.
- Excluded: construction, history-array allocation, model generation, imports, camera/detector work, association and file I/O. Construction has 100 separate recorded samples per engine/case.
- All calculations use float64. Missing observations occur every nineteenth step, including the first; variable intervals change both F and Q.
- OpenBLAS, OMP and MKL thread settings are fixed to one before imports, and OpenCV is set to one thread.
- Numerical comparisons use `rtol=2e-9`, `atol=2e-10`; per-case maximum differences are retained.
- A separate instrumented pass records every per-step latency and p50/p95/p99. Those samples include timer perturbation and are not the same pass used for median whole-loop timings.
- Raw whole-loop, constructor and step samples are retained. The host is shared, without fixed affinity/frequency or exclusive CPU allocation.

| Workload | Persistent elapsed range | Instrumented step p50 / p95 / p99 |
| --- | ---: | ---: |
| 1d fixed dt | 18.54–28.14 ms | 3.31 / 3.95 / 23.20 µs |
| 1d variable dt | 33.22–45.06 ms | 4.89 / 5.84 / 30.05 µs |
| 2d fixed dt | 20.03–32.75 ms | 3.68 / 4.40 / 40.49 µs |
| 2d variable dt | 32.63–47.04 ms | 5.53 / 8.13 / 62.85 µs |
| 3d fixed dt | 30.99–48.44 ms | 4.48 / 5.08 / 30.38 µs |
| 3d variable dt | 47.26–65.95 ms | 6.88 / 9.06 / 94.10 µs |

Recorded environment: INTEL(R) XEON(R) PLATINUM 8573C; Linux-6.18.64-x86_64-with-glibc2.41; Python 3.12.16; NumPy 2.5.5; SciPy 1.18.1; FilterPy 1.4.5; OpenCV 5.1.0. Release Rust build with thin LTO and one codegen unit.

Reproduce in a fresh interpreter after installing a release wheel or source build:

```bash
python -m pip install filterpy==1.4.5 opencv-python-headless
python benchmarks/streaming.py --steps 5000 --repeats 7 --opencv --output benchmarks/streaming_results.local.json
```

Pin the recorded dependency versions when reproducing the exact environment. `--opencv` requires OpenCV; omitting it leaves the three FilterPy/FliterRs engines.

## Native multi-object tracking: development measurements

The [native benchmark](examples/tracking_benchmark.rs) measures synchronous tracker updates on deterministic separated trajectories with reordered detections and brief misses. It validates IDs and observation counts outside timing. Each case has 100 warmup frames and 500 measured frames; source, compiler, raw latency samples and executable hashes are in [tracking_results.json](benchmarks/tracking_results.json).

| Active tracks | Median | p95 | p99 | Maximum | Process RSS after case |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 16 | 0.078 ms | 0.209 ms | 0.319 ms | 4.672 ms | 1,532 KiB |
| 64 | 0.645 ms | 1.219 ms | 1.875 ms | 2.691 ms | 2,076 KiB |
| 128 | 1.882 ms | 2.843 ms | 3.786 ms | 6.169 ms | 2,692 KiB |

The benchmark executable was **645,904 bytes** (630.8 KiB) on this Linux x86-64 build. This is one linked benchmark program, not a general library-size measurement. The largest reported process high-water mark was 2,732 KiB. RSS/HWM include the runtime and benchmark buffers; HWM is cumulative across cases. They do not measure Python, detector, model, video or gateway memory.

The timed interval includes gating, global assignment, filtering, internal copies and returned-track construction. It excludes input generation, validation, output destruction and reporting. Dense or crowded scenes can be more expensive than this fixture: the assignment workspace grows with `T * (D + T)` and worst-case solver time with `T² * (D + T)`. No competing complete tracker was timed, so these measurements establish no complete-tracker speedup claim.

```bash
cargo run --locked --release --no-default-features --features tracking --example tracking_benchmark -- --tracks 16,64,128 --frames 500 > benchmarks/tracking_results.local.json
```

The executable emits the raw workload and timing report. The published file additionally records the host, compiler, build command, source hashes and executable hash captured by the measurement runner.

## Application-level interpretation

A faster filter or tracker changes only its share of the pipeline. Video decoding, inference, queues, timestamp age and downstream work require their own measurement. These development benchmarks make no claim about camera FPS, hardware-independent speed, tracking identity accuracy, calibrated sensor accuracy, energy use or hard real-time deadlines.

## Real SKAB sensor replay

The [SKAB evaluation](docs/IIOT_SKAB.md) adds real industrial-testbed recordings
with a frozen calibration/validation/evaluation protocol. Prediction quality and
runtime are reported separately; a favorable speed ratio does not establish
physical-state accuracy or effective fault detection.

The scalar timing workload has 2,938 observations per channel across three fixed
recordings. Seven repetitions use randomized implementation order. Each Rust
variant matches FilterPy 1.4.5 forecasts, states and covariances before timing.

| Channel | FilterPy 1.4.5 | FliterRs, model reuse | FliterRs, setter each step | FilterPy / reused |
| --- | ---: | ---: | ---: | ---: |
| Pressure | 115.56 ms | 25.65 ms | 40.76 ms | 4.51x |
| Temperature | 97.58 ms | 26.51 ms | 28.14 ms | 3.68x |
| Volume Flow RateRMS | 94.85 ms | 21.51 ms | 26.35 ms | 4.41x |

Model reuse avoids resetting identical F/Q matrices when dt is unchanged:
321 setters instead of 2,935, with equivalent outputs. Times include the complete
Python replay loop, initialization, arrays and forecast/state/covariance/status
access. They exclude parsing, calibration, serialization and plotting. Rust's
public update additionally returns NIS; the FilterPy path does not manually add
that diagnostic. The comparison is not a native-only microbenchmark.

Recorded on the shared Intel Xeon Platinum 8573C Linux host with Python 3.12.16,
NumPy 2.5.5, SciPy 1.18.1, FilterPy 1.4.5 and an installed release FliterRs wheel.
BLAS/OpenMP thread environment variables were one. Raw samples show substantial
variation; repeat on target hardware before deployment claims. These whole-loop
medians are not per-update p99, memory measurements or sensor-to-decision latency.

[Raw results](benchmarks/iiot_skab_results.json) retain every repetition, numerical
agreement, source and installed-module hashes, protocol and dataset manifests.
The [methodology](docs/IIOT_SKAB.md) also retains less favorable results: fixed
gating substantially worsens temperature and flow prediction in some recordings.
