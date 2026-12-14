# Documentation

FliterRs 0.1.0 provides native Rust and Python APIs for linear Kalman filtering, fixed-model batch estimation and RTS smoothing.

| Guide | Contents |
| --- | --- |
| [Installation](INSTALLATION.md) | Python wheels, source builds, platform requirements and Rust dependencies |
| [API reference](API.md) | Constructors, model matrices, array shapes, filtering, controls and smoothing |
| [Compatibility](COMPATIBILITY.md) | FilterPy 1.4.5 behavior, numerical requirements and unsupported APIs |
| [Benchmarks](../BENCHMARKS.md) | Measured timings, methodology, environment and reproduction commands |
| [Datasets](DATASETS.md) | Time-series inputs, reference measurements and real-data evaluation |
| [Verification](../verification/README.md) | Numerical tests, native checks and recorded CI runs |

## Examples

- [Python tracking and smoothing](../examples/tracking_demo.py)
- [Native Rust tracking](../examples/tracking.rs)
- [Synthetic tracking output](../examples/output/tracking_demo.png)

## Project references

- [Package overview and quick start](../README.md)
- [License](../LICENSE)
- [Third-party notices](../THIRD_PARTY_NOTICES.md)
- [Upstream reference](../upstream.lock.json)
- [Issue tracker](https://github.com/Abinavmoto/FliterRs/issues)
