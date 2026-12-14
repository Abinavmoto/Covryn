# Development roadmap

Covryn focuses on reusable estimation and detection-to-track components. The library accepts numerical observations; applications provide detector inference, timestamp synchronization, transport and event policies.

## Current development milestone

The library provides persistent native filter state, explicit model setters, continuous process-noise covariance, innovation queries, optional gated corrections and bounded multi-object tracking. Its examples demonstrate unordered detections, missing observations, expiry, sensor uncertainty and response delay. These capabilities remain alpha until their release and evaluation gates are met.

Common small filters now have stack-backed numerical paths and reusable Python
measurement storage. Caller-owned output buffers are optional. The tracker adds
opt-in high/low-confidence association, bounded lost-track retention and guarded
reactivation. Existing interfaces and default association behavior are preserved.
The preferred Python namespace is `covryn`, with `filterpy_rust` retained.

The [SKAB IIoT evaluation](IIOT_SKAB.md) now provides a reproducible real-data baseline with a frozen calibration/evaluation split, overlap and annotation-conflict handling, causal prediction metrics, separately labeled corruption tests and measured replay costs. It shows comparable behavior to a tuned EMA and substantial failures from fixed gating during some process changes. It is an initial testbed study, not a general industrial accuracy qualification.

## Evaluation gates

The [scalar sensor adapter](SENSOR_STREAMS.md) adds atomic timestamped events,
separate observation/acceptance/incorporation ages and opt-in reacquisition.
Its [development replay](IIOT_RECOVERY.md) interrupts the previously observed
temperature rejection episode while preserving the original gate evidence.
An independent holdout and deployment measurements remain evaluation gates.

| Gate | Required evidence |
| --- | --- |
| Numerical and API behavior | Independent analytic checks, supported-subset comparisons with FilterPy 1.4.5 and 2.0.0, invalid-input rollback and installed-wheel tests |
| Tracking quality | Held-out detection recordings, declared calibration split, identity and coverage metrics, difficult crossings and occlusions |
| Sensor usefulness | Raw/EMA/Kalman comparisons against an independent reference, noise and response-delay metrics, explicit units and missing-data behavior |
| Performance | Complete component timing, output parity, raw samples, source/build versions and comparison with an optimized native baseline |
| Footprint | Native and Python deployment measurements reported separately; memory at different object counts and on intended edge hardware |
| Distribution | Versioned source and wheels, licenses, reproducible installation instructions and successful platform checks |

Synthetic demonstrations verify controlled behavior. They do not replace held-out recordings, hardware measurements or application validation.

## Next work

1. Evaluate the explicit scalar staleness/recovery policy on a new holdout and intended hardware. Keep the development regression separate from independent accuracy evidence. Seek independent sensor references before claiming improved physical accuracy, and measure the additional audit/atomicity cost before applying earlier speed ratios.
2. Add an external evaluation harness for standard detection formats and TrackEval-compatible output. Keep annotations out of association and parameter tuning on held-out data.
3. Publish ARM and x86-64 measurements using the same replay inputs and complete output contract. Include dense scenes and long runs when evaluating capacity and latency tails.
4. Extend the measured small-matrix and boundary optimizations only where profiling
   shows remaining costs. Evaluate dense assignment workspace and retained-track
   capacity before introducing concurrency or new dependencies.
5. Produce a versioned community release after the documented behavior, installation and reproducibility checks pass.

Additional filter families, appearance models, automatic covariance adaptation and embedded static-matrix support require separate designs and evidence. No schedule or performance guarantee is attached to these proposals.

## Application boundary

Protocol clients, video decoders, neural runtimes and application-specific workflow inference belong in adapters or applications. A small shared core lets users choose those dependencies independently and scale separate streams according to their infrastructure.

See [Contributing](../CONTRIBUTING.md) for useful bug reports, reproducible performance submissions and new-model proposals.
