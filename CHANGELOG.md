# Changelog

## Unreleased

### Added

- Persistent Python `StreamingKalmanFilter` with owned native state and copied
  outputs, leaving the mutable compatibility facade intact.
- Atomic process/measurement model setters, explicit state reset and
  nonmutating innovation/NIS diagnostics in Rust and Python.
- Opt-in gated updates with accepted, rejected and missing outcomes.
- Continuous white-noise covariance helper for dimensions 2, 3 and 4.
- Optional detector-independent multi-object tracking with timestamped boxes,
  class-compatible global assignment, confirmation, bounded capacity and expiry.
- Synthetic detection and industrial sensor examples, reproducible replay
  formats, streaming and tracking benchmarks, and contribution guidance.

## 0.1.0

- Linear Kalman prediction/update, fixed-model batch filtering and RTS smoothing.
- Native Rust API and a documented FilterPy 1.4.5-compatible NumPy subset.
- Discrete white-noise covariance helper and reproducible batch benchmarks.
- Verified CPython 3.12 CI wheels for Linux, macOS and Windows.
