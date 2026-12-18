# Development roadmap

Covryn focuses on reusable estimation and detection-to-track components. The library accepts numerical observations; applications provide detector inference, timestamp synchronization, transport and event policies.

## Current development milestone

The library provides persistent native filter state, explicit model setters, continuous process-noise covariance, innovation queries, optional gated corrections and bounded multi-object tracking. Its examples demonstrate unordered detections, missing observations, expiry, sensor uncertainty and response delay. These capabilities remain alpha until their release and evaluation gates are met.

Common small filters now have stack-backed numerical paths and reusable Python
measurement storage. Caller-owned output buffers are optional. The tracker adds
opt-in high/low-confidence association, bounded lost-track retention and guarded
reactivation. Existing interfaces and default association behavior are preserved.
The preferred Python namespace is `covryn`, with `filterpy_rust` retained.

The next development priority is object tracking and its supporting algorithms.
An opt-in Gaussian-likelihood association metric now addresses one form of
competition between stale predictions and recent tracks. Exact detection-index
assignments expose the resulting decisions to adapters and applications. The
synthetic comparison retains a counterexample where the new metric is worse;
neither policy establishes physical identity in ambiguous observations.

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

## What we learned from 14 videos

[The research tracker](TRACKING_RESULTS.md) missed more people than
the current source version on every video. Moving boxes alone cannot
close that gap. The next experiment should measure two decisions separately.
Which boxes should we keep after a gap? Where should each box sit when two
people overlap? Check the same people frame by frame, then test the frozen
changes on new recordings before changing the defaults.

## Next work

1. Evaluate the [directional counter](../examples/connectors/COUNTING.md) on
   webcam or permitted public clips following the
   [tracking tasks](CONTRIBUTOR_TRACKING_TASKS.md). Preserve exact detections
   and independent event/identity labels. Keep whole recordings out of
   parameter tuning and turn failures into small numerical reproducers.
2. Validate the [video profile](../benchmarks/mot/VIDEO.md) on unseen camera
   recordings with independent identity labels. It reduced false positives
   and ID changes on MOT17 sequences 10 and 13, which were part of tuning.
   Keep detector inputs fixed and measure missed and duplicate crossings
   independently of trajectory scores.
3. Experiment with observation-history direction and gap recovery for crossings
   and nonlinear motion. Include reversals, stationary targets and noisy boxes.
   The current likelihood metric cannot add a crossing cue when all candidate
   tracks are matched; retain simpler baselines and losing cases.
4. Profile assignment, projection and the Python boundary. Evaluate candidate
   graph components and workspace reuse while preserving the documented matching
   objective and rollback behavior. Record sparse/crowded scenes, raw latency
   samples and memory on ARM and x86-64. Historical timings do not measure the
   current audit-record output or optional likelihood policy.
5. Evaluate optional external appearance/geometry evidence only when measured
   failures justify it, with a dependency-free fallback. Cross-camera identity,
   camera-motion compensation and calibrated 3D require separate designs.
6. Retain the sensor holdout/hardware evaluation and versioned release gates.
   Scalar reacquisition still needs independent sensor evidence; the current
   development replay is separate from qualification of a customer process.

Additional filter families, appearance models, automatic covariance adaptation and embedded static-matrix support require separate designs and evidence. No schedule or performance guarantee is attached to these proposals.

## Application boundary

Protocol clients, video decoders, neural runtimes and application-specific workflow inference belong in adapters or applications. A small shared core lets users choose those dependencies independently and scale separate streams according to their infrastructure.

See [Contributing](../CONTRIBUTING.md) for useful bug reports, reproducible performance submissions and new-model proposals.
