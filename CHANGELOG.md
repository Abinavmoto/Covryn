# Changelog

## Unreleased

### Added

- Native Rust and Python scalar sensor adapters with timestamp validation,
  three distinct observation ages, freshness queries and atomic observation
  processing, including rollback after numerical failures.
- Opt-in reacquisition after a duration/count/gap/span-confirmed sequence of
  rejected readings; recovery preserves the original gate decision and NIS.
- Synthetic spike/step/missing-data recovery example and a separately labelled
  development replay of the previously inspected SKAB temperature failure.
- Reproducible SKAB industrial sensor evaluation with a pinned external Kaggle
  dataset, causal parameter selection, overlap/annotation-conflict controls,
  optional JSONL audit records and controlled-corruption comparisons.
- Equivalent-equation scalar replay timings with recorded process-model reuse,
  plus offline parser and causal replay tests.
- Installed-wheel supported-subset checks against FilterPy 2.0.0 alongside the
  unchanged FilterPy 1.4.5 reference environment.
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
