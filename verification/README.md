# Verification

## Association costs and exact input assignments

The local Linux x86-64 CPython 3.12 release wheel passed on 15 December 2026.
This build adds the optional Gaussian-likelihood metric and exact detection-row
assignments. Existing constructors retain the Mahalanobis default.

| Check | Result | Evidence |
| --- | --- | --- |
| Native core, default features disabled | 45 passed | [Core log](association_native_core.txt) |
| Native core with tracking | 76 passed | [Tracking log](association_native_tracking.txt) |
| Installed wheel against FilterPy 1.4.5 | 142 passed | [Python log](association_python_1_4_5.txt) |
| Same installed wheel against FilterPy 2.0.0 | 142 passed | [Python log](association_python_2_0_0.txt) |
| Formatting, Clippy and patch whitespace | Passed | [Manifest](association_checks.json), [Clippy](association_clippy.txt) |
| Isolated installed-wheel imports and namespace identity | Passed | [Smoke log](association_wheel_smoke.txt) |
| Default behavior against main `0f8248d` | 480 frame updates, byte-identical existing outputs | [Comparison](association_default_comparison.json), [fixture](association_default_fixture.py) |
| Five synthetic association scenarios | Completed, including gain and loss cases | [Full results](../benchmarks/association_policy_results.json), [summary](association_example.txt) |

The [manifest](association_checks.json) records the source, wheel and installed
module hashes. New tests compare signed-cost assignment with exhaustive small
cases, verify likelihood against the native Gaussian innovation calculation,
exercise extreme covariance scales, preserve rollback and cover every mapping
stage. Original input indices survive filtering and reordering; predictions and
suppressed detections have no association record.

The stale-competition fixture changes one scored ID transition to zero; the
returning-stale-target counterexample changes zero to one. Crossing ambiguity
is retained and marked unscored. These results are synthetic policy diagnostics,
not HOTA/IDF1, real-video accuracy, or runtime measurements. Audit records add
bounded storage and sorting; previous tracking timings do not characterize
this implementation. Platform CI results belong to the exact PR commit.

## Covryn integration and boundary validation

The final local Linux CPython 3.12 release wheel passed on 14 December 2026.
This build includes the Covryn namespace, confidence tracking, numerical
optimizations, and the final NumPy overlap/alignment fixes.

| Check | Result | Evidence |
| --- | --- | --- |
| Native core, default features disabled | 45 passed | [Core log](covryn_native_core.txt) |
| Native core with tracking | 69 passed | [Tracking log](covryn_native_tracking.txt) |
| Installed wheel against FilterPy 1.4.5 | 135 passed | [Python log](covryn_python_1_4_5.txt) |
| Same installed wheel against FilterPy 2.0.0 | 135 passed | [Python log](covryn_python_2_0_0.txt) |
| Formatting and Clippy, warnings denied | Passed | [Formatting](covryn_format.txt), [Clippy](covryn_clippy.txt) |
| Wheel payload and isolated namespace identity | Passed for `covryn` and `filterpy_rust` | [Smoke check](covryn_wheel_smoke.txt) |
| Five Python examples and the native example | Passed | [Complete manifest](covryn_checks.json) |

The [manifest](covryn_checks.json) records commands, source/test hashes, the
compiler, and the actual installed wheel hash. The namespace regressions verify
shared public types and existing serialized result module paths. Buffer
regressions include overlapping arrays with independent memoryview owners,
unaligned native inputs, positive/negative byte strides, valid disjoint
interleaving, and state/output preservation after errors.

The earlier numerical-core source is unchanged. The recorded Python timing
captures below predate the additional overlap/alignment checks; they are not
measurements of this final wheel. Remote CI results are reported separately on
the PR for the exact pushed commit.

## Historical optimization and confidence tracking

The local Linux CPython 3.12 release wheel passed the complete suite on
14 December 2026. These checks cover the small-matrix core, buffer APIs,
two-stage association, retained lost tracks, and both Python import namespaces.
They are separate from the historical milestones below.

These records predate the Covryn naming change and retain the earlier working
namespace in their logs and source hashes. They do not verify the renamed wheel;
the current [wheel check](../scripts/install_built_wheel.py) verifies `covryn`
alongside the supported `filterpy_rust` imports.

| Check | Result | Evidence |
| --- | --- | --- |
| Native core with default features disabled | 45 passed | [Core log](optimization_native_core.txt) |
| Native core with tracking | 69 passed | [Tracking log](optimization_native_tracking.txt) |
| Installed wheel against FilterPy 1.4.5 | 127 passed | [Python log](optimization_python_1_4_5.txt) |
| Same installed wheel against FilterPy 2.0.0 | 127 passed | [Python log](optimization_python_2_0_0.txt) |
| Formatting and Clippy, warnings denied | Passed | [Formatting](optimization_format.txt), [Clippy](optimization_clippy.txt) |
| Wheel payload, isolated imports and object identity | Passed for `kalmanflux` and `filterpy_rust`, including public submodules | [Smoke check](optimization_wheel_smoke.txt) |
| Existing sensor/detection examples and two-stage replay | Completed | [Check manifest](optimization_checks.json), [Tracking replay](optimization_two_stage_tracking.txt) |

The [manifest](optimization_checks.json) records actual commands, exit codes,
compiler, final wheel hash and source hashes. Numerical regression tests compare
specialized paths with forced dynamic calculations, analytic results and both
independent FilterPy references. They cover controls, changing models,
semidefinite/ill-conditioned covariances, gate boundaries and numerical failures.
Buffer tests cover copied ownership, valid disjoint views, forbidden overlap and
unchanged outputs on error. Tracking tests cover confidence thresholds, active
priority, lost expiry/reactivation, bounded capacity, and rollback of a retained
lost pool after numerical failure.

Performance evidence is kept separately in the
[optimization report](../docs/PERFORMANCE_OPTIMIZATION.md). The synthetic tracking
replay verifies policy behavior; it is not a held-out camera accuracy benchmark.
The [workflow](../.github/workflows/ci.yml) runs the native and installed-wheel
checks on Linux, Windows and macOS. Exact-commit results are available in the
[PR checks](https://github.com/Abinavmoto/Covryn/pull/3/checks).

## Streaming and tracking development milestone

Local Linux x86-64 verification on 14 December 2026 passed against the rebuilt and installed CPython 3.12 release wheel. This section records the development snapshot; the CI section below preserves the earlier release-baseline run.

| Check | Result | Evidence |
| --- | --- | --- |
| Python numerical/API/example suite | 69 passed | [Python log](streaming_python_tests.txt) |
| Native core, default features disabled | 24 passed | [Core log](streaming_native_core.txt) |
| Native core with tracking enabled | 36 passed, including 12 tracker tests | [Tracking log](streaming_native_tracking.txt) |
| Formatting and Clippy, warnings denied | Passed with Python/tracking features | [Formatting](streaming_format.txt), [Clippy](streaming_clippy.txt) |
| Three Python streaming examples | Completed | [Detections](streaming_detection_example.txt), [IIoT](streaming_iiot_example.txt), [Multi-object](streaming_multi_object_example.txt) |
| Native estimation and multi-object examples | Completed | [Estimation](streaming_native_example.txt), [Multi-object](streaming_native_multi_object_example.txt) |
| Streaming output parity and measurements | Six workloads, four engines; all parity checks passed | [Raw results](../benchmarks/streaming_results.json) |
| Native tracking measurements | 16/64/128 tracks; identity and observation checks passed on the separated fixture | [Raw results](../benchmarks/tracking_results.json) |

The [check manifest](streaming_checks.json) records commands, exit codes, compiler and wheel hashes. Benchmark source and installed-module hashes identify the measured implementation. The benchmark reports explicitly distinguish the recorded base commit from the development source hashes; the base alone is not the measured revision.

New coverage includes continuous-noise composition and FilterPy comparison, variable-time models, full-covariance innovation scores, gate equality/rejection/missing semantics, state ownership, setter/reset atomicity, global assignment checked against brute-force solutions, class/size gating, expiry, ID/capacity rollback, Python capacity preflight and reference-label isolation. The complete upstream FilterPy suite and real-camera tracking accuracy are not established by these checks.

The workflow now checks both native feature configurations, the installed-wheel suite and streaming examples on its three-platform matrix. Consult the [workflow history](https://github.com/Abinavmoto/Covryn/actions/workflows/ci.yml) for exact-commit platform results; local verification alone is not a claim that this development snapshot has passed every platform.

## Continuous integration

[Run 49215212099](https://github.com/Abinavmoto/Covryn/actions/runs/49215212099) passed for commit [`fffbe51`](https://github.com/Abinavmoto/Covryn/commit/fffbe51). Each platform built a release wheel, installed that exact artifact and passed the numerical test suite against **FilterPy 1.4.5**.

| Platform | Python | Python tests | Rust tests | Wheel |
| --- | --- | ---: | ---: | --- |
| Linux x86-64 | CPython 3.12 | 27 passed | 11 passed | manylinux 2.28 |
| Windows x86-64 | CPython 3.12 | 27 passed | 11 passed | Native Windows |
| macOS ARM64 | CPython 3.12 | 27 passed | 11 passed | Apple Silicon |

Each job also passed Rust formatting, Clippy with the Python feature enabled and warnings denied, and the native tracking example. The [workflow](../.github/workflows/ci.yml) publishes wheel artifacts only after these checks succeed.

The [wheel installation check](../scripts/install_built_wheel.py) validates package metadata, the compiled extension and retained license notices. It then installs the wheel and runs an isolated import and analytic scalar-filter check from outside the repository. The subsequent Python suite tests the installed package against the independent reference.

Run-specific logs and wheel artifacts are available on the linked Actions run. The [workflow history](https://github.com/Abinavmoto/Covryn/actions/workflows/ci.yml) records results for other commits. The matrix verifies CPython 3.12 on the three platforms above; package metadata alone does not establish test coverage for additional Python versions or architectures.

## Numerical and API coverage

The [Python suite](../tests/test_parity.py) covers:

- Scalar analytic results and multivariate state, covariance and diagnostic comparisons with FilterPy 1.4.5.
- Stepwise and batch filtering, both update orders, control inputs, missing observations and empty sequences.
- Fixed-model RTS smoothing and discrete white-noise covariance helpers.
- Flat and column states, noncontiguous inputs and input immutability.
- Covariance symmetry and positive semidefiniteness, likelihoods and Mahalanobis distance.
- Invalid shapes, nonfinite inputs, singular innovations, unsupported options and state preservation after failed operations.

General oracle comparisons use `rtol=2e-10` and `atol=2e-11`; individual analytic and covariance checks use their specified tolerances. Regression cases cover all-missing batches, late batch failures and mutable model dimensions inconsistent with the filter instance. The 11 native Rust tests independently cover analytic filtering and smoothing, validation, failure atomicity, controls, missing observations and noise helpers.

This suite verifies the implemented subset. It does not run the complete upstream FilterPy test suite or establish compatibility with unsupported filters and options.

## Local execution records

The files in this directory record the initial Linux x86-64 verification on 14 December 2026, before the remote CI runs. The [environment snapshot](environment.json) retains that local run's versions and status; the CI results above document the later platform checks.

| Check | Result | Record |
| --- | --- | --- |
| Release extension build and installation | Passed on CPython 3.12 | [Environment](environment.json) |
| Python tests | 27 passed | [Python log](python_tests.txt) |
| Native Rust tests | 11 passed | [Rust log](rust_tests.txt) |
| Rust formatting | Passed | [Formatting log](rust_format.txt) |
| Clippy with warnings denied | Passed | [Environment](environment.json) |
| Native tracking example | Completed | [Example log](native_example.txt) |
| Synthetic Python tracking example | Produced CSV, metrics and plot | [Tracking log](tracking_demo.txt) |
| Four benchmark workloads | Numerical comparisons passed; timing samples recorded | [Benchmark data](../benchmarks/results.json) |

Performance methodology, results and measurement limits are documented in [BENCHMARKS.md](../BENCHMARKS.md).
