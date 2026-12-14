# Why this project starts with FilterPy

Research date: 14 December 2026. This is a selection rationale, not a claim of a complete port, production qualification, or a unique invention.

## Decision

Select [rlabbe/filterpy](https://github.com/rlabbe/filterpy), beginning with a clearly documented subset of its linear Kalman filtering functionality. It offers a useful combination of an established Python audience, direct use in object tracking, permissive licensing, understandable reference equations, and an upstream explanation of a relevant performance limitation.

The intended benefit is faster execution of repeated small filtering operations and straightforward integration into Rust applications. Any improvement must be measured on equivalent workloads. Rewriting source code in Rust does not, by itself, improve estimation accuracy or prove application-level acceleration.

## Shortlist

GitHub stars below are approximate displayed values observed during research. They measure interest, not active users, installed systems, revenue, or production deployments. No download estimates are used.

| Repository | Approximate stars | Upstream license | Assessment for this project |
| --- | ---: | --- | --- |
| [FilterPy](https://github.com/rlabbe/filterpy) | 3.9k | MIT | Selected. A bounded numerical core, identifiable small-matrix overhead, and direct downstream imports make a correctness-first port practical. Existing Rust implementations remain important competitors. |
| [transitions](https://github.com/pytransitions/transitions) | 6.6k | MIT | Strong alternative for dynamic state machines. [SWRI ConnTact](https://github.com/swri-robotics/ConnTact) uses it for compliant robotic assembly. Dispatch is portable, but callback semantics are extensive and application bottlenecks are less clearly established. |
| [PythonRobotics](https://github.com/AtsushiSakai/PythonRobotics) | 30.9k | MIT | Excellent source of educational algorithms and demonstrations. Its upstream purpose is a code collection and textbook; porting its entire assortment would not produce a focused runtime with one clear compatibility promise. |
| [LeRobot](https://github.com/huggingface/lerobot) | 29.4k | Apache-2.0 | Strong physical-AI ecosystem, but a whole-repository rewrite includes models, datasets, training and hardware integrations. Its PyTorch basis means translating Python orchestration alone does not establish faster tensor computation. Profile a specific subsystem before considering a port. |
| [ruptures](https://github.com/deepcharles/ruptures) | 2.1k | BSD-2-Clause | Useful for detecting changes in industrial time series. [ruptures-rs](https://pypi.org/project/ruptures-rs/) and [fastpelt](https://github.com/ritchie46/fastpelt) already address Rust acceleration, reducing the case for another undifferentiated port. |
| [tsfresh](https://github.com/blue-yonder/tsfresh) | 9.5k | MIT | Useful for signal feature extraction, with a larger compatibility burden. [tsfresh-rs](https://pypi.org/project/tsfresh-rs/) already advertises Python-compatible Rust feature extraction. Its performance claims were not independently reproduced in this selection exercise. |

This is an engineering judgment, not a mathematically derived ranking. A larger star count would not compensate for an unsuitable bottleneck or unmanageable scope.

## Evidence behind the choice

### 1. Upstream identifies a specific optimization opportunity

FilterPy's [README](https://github.com/rlabbe/filterpy#readme) explains that its educational goal sometimes takes priority over performance. It specifically discusses NumPy overhead for small matrices and reports promising experiments with Numba. This supports investigating repeated small updates; it does not establish that Rust is the only solution or that every filter will benefit.

For larger matrices, optimized numerical libraries can dominate runtime. A hand-written Rust matrix implementation should not be assumed to outperform them. Avoid extrapolating a small-state benchmark to arbitrary state dimensions.

### 2. There is inspectable downstream use

[SORT's source](https://github.com/abewley/sort/blob/master/sort.py) imports FilterPy's `KalmanFilter` for tracking. [Norfair's filtering module](https://github.com/tryolabs/norfair/blob/master/norfair/filter.py) includes a FilterPy-backed implementation as well as a specialized optimized implementation. These are concrete integration examples, not estimates of how many people run either project.

Norfair is also an important caution: a specialized model can already avoid much of a general filter's overhead. A fair comparison should include such relevant alternatives, rather than selecting only the slowest baseline.

### 3. The initial boundary can be made explicit

An initial linear filter supports a useful, independently testable numerical contract: predict, incorporate a measurement, and update both the estimated state and uncertainty. This creates a tractable first deliverable for sensor processing, tracking experiments and replaying recorded measurements.

Those uses are prospective applications. This research does not demonstrate suitability for a specific Procomm instrument, robot, safety function, or validated pharmaceutical process.

## Existing Rust competition

There is already substantial work here. This project must not be marketed as the first Rust Kalman library or the first FilterPy port.

| Existing project | What its primary documentation establishes | Consequence |
| --- | --- | --- |
| [smelly](https://docs.rs/smelly/latest/smelly/) | Explicitly derives from FilterPy; documents linear, extended and unscented Kalman filters, `f32`/`f64`, `no_std`, and reference data generated with FilterPy. | Direct overlap. Its existence invalidates a novelty claim based on language alone. Its documentation does not establish a complete Python API replacement or dominant adoption. |
| [kalmanfilt](https://github.com/trueb2/kalmanfilt) | Explicitly describes a port of FilterPy for Rust. | Another direct predecessor to acknowledge and evaluate. |
| [minikalman](https://docs.rs/crate/minikalman/0.9.0) | Describes static-buffer filtering for desktop and microcontrollers, multiple Kalman variants, smoothers and fixed-point support. | A serious alternative for embedded deployment. Building another embedded filter is insufficient differentiation. |
| [norfair-rs](https://pypi.org/project/norfair-rs/0.4.3/) | Offers a Rust tracker, Python bindings and multiple filter choices, including a FilterPy-equivalent option. | For a user whose actual goal is faster Norfair tracking, adopting or contributing to this project may be more useful than replacing its filtering core separately. |

The search did not establish a dominant, complete Python-compatible Rust replacement for all of FilterPy. That is a limited search finding, not proof of absence. Existing-project speed claims are author-reported until reproduced under equivalent conditions.

## What the first deliverable should promise

Promise a working Rust implementation of the specifically listed subset, its documented numerical behavior, reproducible validation and a reproducible benchmark. Preserve upstream licensing and attribution, identify the upstream version or commit used as the behavioral reference, and disclose deliberate differences.

Do not imply coverage of every FilterPy module. Extended/unscented filters, particle filters, smoothers and Python API compatibility require their own implementation and verification. A native Rust library alone is not a drop-in Python package. Python integration becomes useful when enough work can remain inside the native runtime to amortize boundary and conversion costs.

The opportunity to earn adoption is in dependable compatibility, packaging, integration examples and measured workload benefits. Those remain development goals until demonstrated.

## Measurement and continuation criteria

1. **Correctness before speed:** compare both state estimates and covariance matrices against a pinned FilterPy reference using stated floating-point tolerances. Cover representative dimensions, controls, repeated updates and the supported error behavior. Equivalent-looking trajectories can conceal covariance errors.
2. **Separate measurements:** report native update throughput separately from a complete Python-facing or command-line workload. Do not charge process startup, parsing or output only to one implementation.
3. **Record conditions:** use release-mode Rust; identify interpreter, dependency and compiler versions, machine, model sizes, sample counts, threading settings and timing repetitions. Report dispersion and absolute durations as well as ratios.
4. **Use credible baselines:** before a public superiority claim, compare the relevant existing Rust implementations and specialized or compiled Python alternatives. Never describe a speedup over Python as a speedup over all available Kalman software.
5. **Continue only with evidence:** seek a downstream integration where this implementation reduces meaningful cost or latency without unacceptable maintenance burden. If an existing library already meets that need, contributing to it may be the better engineering decision.

The first result is a foundation for evaluation. Production readiness, deployment on particular hardware, broader API parity and commercial demand require additional evidence.


## Live package download check

The [PyPIStats API](https://pypistats.org/api/packages/filterpy/recent), requested on 14 December 2026, returned 1,993,523 download requests for its last-month window, 454,339 for last week and 58,210 for last day. These include repeat installations and automated jobs; they are not counts of unique users or deployed robots. The exact research snapshot is recorded in `docs/research_snapshot.json`.
