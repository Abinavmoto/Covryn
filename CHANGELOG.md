# Changelog

## Unreleased

### Changed

- The browser WASM tracker now defaults to native v0.2.0 `for_video` overlap
  matching at 416×416 and 10 processed frames per second. Existing
  `update` / `reset` calls keep the same buffer layout. Birth and high-score
  thresholds follow the video profile. Select the `legacy` profile to restore
  the previous NIS-only browser settings.

### Added

- Browser tracker profile and parameter selection for `video`,
  `shared_motion`, `dense`, `unscored` and `legacy`, including retention and
  confidence overrides.
- Opt-in predicted boxes for coasting tracks, with age and frames since the
  last observation. Association IDs are unchanged by this output.
- Native `MultiObjectTracker.config()` and `reconfigure()` so adapters can
  apply bounded setting changes without dropping the video policy.
- [Browser tracker notes](browser/tracker/README.md) for the JS API, limits
  and a Node WASM timing run.

## [0.2.0](https://github.com/Abinavmoto/Covryn/releases/tag/v0.2.0) · 19 December 2026

### Added

- Opt-in video tracking in Rust and Python with resolution-scaled noise,
  frame-rate-aware retention and confidence-weighted overlap assignment.
  Replay and counting accept `--video-fps`. Existing defaults are unchanged.
  See the [MOT17 comparison](benchmarks/mot/VIDEO.md).
- Optional equal weighting for preselected boxes and last-observation
  recovery for stops during occlusion. Replay and counting record both
  settings. See the [MOT20 comparison and recovery tests](benchmarks/mot/ROBUSTNESS.md).
- Two optional video profiles. Shared motion estimates a common image
  translation from scored boxes. Dense matching lets active and retained
  tracks compete for preselected candidates. Replay and counting record
  which settings were used. See the
  [MOT17 and MOT20 identity comparison](benchmarks/mot/IDENTITY.md).
- A [plain-language comparison](docs/TRACKING_RESULTS.md) separates published
  features from the experimental tracker. The website opens on the conveyor
  replay and includes a preview image for shared links.
- A [real apple-grading replay](docs/RECORDING.md) with 60 saved detector
  frames, two event windows and a regression test for the exact crossing.
- A [new construction comparison](benchmarks/mot/holdout) for the released
  shared-motion profile, OC-SORT and ByteTrack. BoostTrack++ and Frigate
  ideas remain in research. The public tracker keeps its existing defaults.

## [0.1.0](https://github.com/Abinavmoto/Covryn/releases/tag/v0.1.0)

### Fixed

- Reject overlapping streaming buffers even when independent NumPy memoryview owners expose the same storage, and validate native measurement layout before constructing Rust views.

### Added

- Experimental, opt-in RGB association in Rust, Python and the browser.
  A five-scene comparison shows when the extra evidence helps and when it
  misleads. Existing motion-only calls and detection records remain valid.
- Optional YOLOX-Nano and NanoDet CPU connectors for image, webcam and video
  input with replayable detection records, track assignments and overlays.
- Browser demo with Rust tracking via WebAssembly, a labeled image comparison,
  recorded video timings and deterministic occlusion checks.
- Frame-aware video sampling, a directional counter for exported detections
  and a whitepaper with a captioned film and interactive ID comparisons.
- Opt-in Gaussian-likelihood tracking association, preserving the default NIS
  ranking, class/motion gates, confidence cascade and cardinality-first objective.
- Exact detection-index/track-ID association records in Rust and Python, with
  explicit birth/update/recovery stages and transactional snapshot semantics.
- Synthetic association-policy comparisons and a contributor guide for detector
  adapters, replay evaluation and industrial counting/dwell applications.
- Python distribution and Rust crate renamed to `covryn`. Existing
  `filterpy_rust` imports and pickle paths still work. Update previous pip
  requirements and Cargo manifests using the [migration guide](docs/NAMING.md).
- Installable `covryn-count` and `covryn-replay` commands, stable-ABI Python
  wheels including Linux ARM64, and a verified Python source archive.
- Stack-backed numerical paths for common small state/measurement dimensions,
  reusable native measurement storage and lightweight correction/innovation
  summaries that preserve Cholesky solves and Joseph covariance updates.
- `StreamingKalmanFilter.update_into` and `copy_state_into` for validated,
  caller-owned output buffers with transactional failures and copied ownership.
- Opt-in confidence-based two-stage tracking: strong detections match first,
  weaker detections recover confirmed active tracks, and weak births are suppressed.
- Bounded lost-track retention, guarded high-confidence reactivation, and
  association diagnostics without appearance models or neural dependencies.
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
- Linear Kalman prediction/update, fixed-model batch filtering and RTS smoothing.
- Native Rust API and a documented FilterPy 1.4.5-compatible NumPy subset.
- Discrete white-noise covariance helper and reproducible batch benchmarks.
