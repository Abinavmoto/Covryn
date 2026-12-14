# Local verification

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

The included CI configuration targets Linux, macOS and Windows. See the live Actions results for actual remote execution; configuration alone is not verification.

Detailed logs: python_tests.txt, rust_tests.txt, rust_format.txt, native_example.txt, tracking_demo.txt. Environment versions are in environment.json. Raw benchmark samples are in ../benchmarks/results.json.
