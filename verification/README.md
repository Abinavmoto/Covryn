# Verification

## Continuous integration

[Run 49215212099](https://github.com/Abinavmoto/FliterRs/actions/runs/49215212099) passed for commit [`fffbe51`](https://github.com/Abinavmoto/FliterRs/commit/fffbe51). Each platform built a release wheel, installed that exact artifact and passed the numerical test suite against **FilterPy 1.4.5**.

| Platform | Python | Python tests | Rust tests | Wheel |
| --- | --- | ---: | ---: | --- |
| Linux x86-64 | CPython 3.12 | 27 passed | 11 passed | manylinux 2.28 |
| Windows x86-64 | CPython 3.12 | 27 passed | 11 passed | Native Windows |
| macOS ARM64 | CPython 3.12 | 27 passed | 11 passed | Apple Silicon |

Each job also passed Rust formatting, Clippy with the Python feature enabled and warnings denied, and the native tracking example. The [workflow](../.github/workflows/ci.yml) publishes wheel artifacts only after these checks succeed.

The [wheel installation check](../scripts/install_built_wheel.py) validates package metadata, the compiled extension and retained license notices. It then installs the wheel and runs an isolated import and analytic scalar-filter check from outside the repository. The subsequent Python suite tests the installed package against the independent reference.

Run-specific logs and wheel artifacts are available on the linked Actions run. The [workflow history](https://github.com/Abinavmoto/FliterRs/actions/workflows/ci.yml) records results for other commits. The matrix verifies CPython 3.12 on the three platforms above; package metadata alone does not establish test coverage for additional Python versions or architectures.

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
