# Verification

## Cross-platform CI

The first complete source-install run passed on Linux x86-64, Windows x86-64 and macOS ARM64 with CPython 3.12: [run 49214293022](https://github.com/Abinavmoto/FliterRs/actions/runs/49214293022), commit `1ca481391d7c8512c3db844411d86ab38a0be174`. Each job passed 27 Python tests, 11 native Rust tests, formatting, Clippy and the native example.

The current workflow builds a platform wheel, checks its archive contents and retained notices, installs that exact file, and tests its import and native computation from an isolated Python process outside the checkout. It then runs the full Python suite against FilterPy 1.4.5. Wheel upload occurs only after the numerical tests and native example succeed. Linux uses a manylinux 2.28 build container; Windows and macOS build on their native runners.

Use the [current Actions results](https://github.com/Abinavmoto/FliterRs/actions/workflows/ci.yml) to check the outcome and artifact availability for a specific commit. A configured job or an earlier green commit does not establish that a later run passed. The workflow deliberately uses currently available NumPy/SciPy releases for compatibility testing; the local benchmark versions below remain fixed in their recorded environment.

## Local verification

All checks below completed on 14 December 2026. This records local execution; remote GitHub Actions status is available in the repository's Actions tab.

| Check | Observed result |
| --- | --- |
| Release Python extension build and install | Passed, Linux x86_64 CPython 3.12 |
| Python parity, boundary and numerical tests | 27 tests passed |
| Native Rust tests | 11 tests passed |
| Rust formatting | Passed |
| Clippy with Python feature and warnings denied | Passed |
| Native tracking example | Ran successfully |
| Python synthetic tracking example | Generated CSV, metrics and plot |
| Four benchmark cases | Correctness check passed; all timing samples recorded |

The reference is released FilterPy 1.4.5. The suite compares state/covariance trajectories and diagnostics, controls, missing data, both batch orders, RTS smoothing, helper ordering, input validation and complete state preservation after failed operations. Regression tests cover all-missing batches and mismatched mutable model dimensions.

Detailed logs: python_tests.txt, rust_tests.txt, rust_format.txt, native_example.txt, tracking_demo.txt. Environment versions are in environment.json. Raw benchmark samples are in ../benchmarks/results.json.
