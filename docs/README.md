# Documentation

Covryn provides native Rust and Python APIs for linear Kalman filtering, persistent streaming estimation, optional object tracking, fixed-model batch estimation and RTS smoothing.

| Guide | Contents |
| --- | --- |
| [What is Covryn?](https://abinavmoto.github.io/Covryn/whitepaper.html) | Project background, interactive tracking examples, use cases and limitations |
| [Installation](INSTALLATION.md) | Python wheels, source builds, platform requirements and Rust dependencies |
| [Replay a real crossing](RECORDING.md) | Change the timing rule on apple-grading footage, then record a fixed-camera test |
| [API reference](API.md) | Constructors, model matrices, array shapes, filtering, controls and smoothing |
| [Streaming](STREAMING.md) | Native state ownership, irregular intervals, innovation scoring and gated updates |
| [Multi-object tracking](MULTI_OBJECT_TRACKING.md) | Unordered detection boxes, association, track IDs, expiry and bounded capacity |
| [Which tracker should I try?](TRACKING_RESULTS.md) | What ships in v0.2.0 and how the experimental variants performed |
| [Industrial comparison](../benchmarks/mot/holdout) | New construction footage, detector coverage, false positives and identity changes |
| [MOT17 comparison](../benchmarks/mot/README.md) | TrackEval results for Covryn, ByteTrack and OC-SORT on identical public detections |
| [Detection measurements](TRACKING.md) | Estimating one already-associated trajectory from timestamped coordinates |
| [Industrial sensors](IIOT.md) | Raw readings, units, uncertainty, missing data and response delay |
| [Timestamped scalar sensors](SENSOR_STREAMS.md) | Freshness, atomic events, explicit reacquisition and audit records |
| [SKAB industrial evaluation](IIOT_SKAB.md) | Real recordings, causal calibration, leakage controls, forecast errors and measured runtime |
| [Recovery development replay](IIOT_RECOVERY.md) | Known SKAB failure, explicit reinitialization, retained evidence and evaluation limits |
| [Compatibility](COMPATIBILITY.md) | Supported FilterPy subset, 1.4.5/2.0.0 reference checks and numerical requirements |
| [Release checklist](RELEASING.md) | Verify the archives, stage release assets and publish packages |
| [Naming and migration](NAMING.md) | Covryn imports, retained compatibility names and Rust dependency alias |
| [Benchmarks](../BENCHMARKS.md) | Measured timings, methodology, environment and reproduction commands |
| [Core and boundary optimization](PERFORMANCE_OPTIMIZATION.md) | Before/after measurements, allocation counts, output buffers and scope |
| [Datasets](DATASETS.md) | Time-series inputs, reference measurements and real-data evaluation |
| [Verification](../verification/README.md) | Numerical tests, native checks and recorded CI runs |
| [Roadmap](ROADMAP.md) | Evaluation gates, planned work and application boundaries |
| [Tracking contributor tasks](CONTRIBUTOR_TRACKING_TASKS.md) | Connector contract, replay checks, counting errors and evaluation criteria |

## Examples

- [Python tracking and smoothing](../examples/tracking_demo.py)
- [Native Rust tracking](../examples/tracking.rs)
- [Directional counting from detections](../examples/connectors/COUNTING.md)
- [Multi-object detection replay](../examples/multi_object_tracking.py)
- [Confidence matching and occlusion replay](../examples/two_stage_tracking.py)
- [Uncertainty-aware association comparison](../examples/association_policy.py)
- [Native multi-object tracking](../examples/multi_object_tracking.rs)
- [Streaming detection measurements](../examples/detection_stream.py)
- [Streaming industrial sensor measurements](../examples/iiot_sensor_stream.py)
- [Scalar sensor recovery](../examples/iiot_recovery.py)
- [Native tracking benchmark](../examples/tracking_benchmark.rs)
- [Synthetic tracking output](../examples/output/tracking_demo.png)

## Project references

- [Package overview and quick start](../README.md)
- [License](../LICENSE)
- [Third-party notices](../THIRD_PARTY_NOTICES.md)
- [Upstream reference](../upstream.lock.json)
- [Issue tracker](https://github.com/Abinavmoto/Covryn/issues)
- [Contributing](../CONTRIBUTING.md)
- [Changelog](../CHANGELOG.md)
