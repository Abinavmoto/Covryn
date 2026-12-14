# Development roadmap

FliterRs focuses on reusable estimation and detection-to-track components. The library accepts numerical observations; applications provide detector inference, timestamp synchronization, transport and event policies.

## Current development milestone

The streaming and tracking branch adds persistent native filter state, explicit model setters, continuous process-noise covariance, innovation queries, optional gated corrections and bounded multi-object tracking. Its examples demonstrate unordered detections, missing observations, expiry, sensor uncertainty and response delay. These capabilities remain alpha until their release and evaluation gates are met.

## Evaluation gates

| Gate | Required evidence |
| --- | --- |
| Numerical and API behavior | Independent analytic checks, FilterPy 1.4.5 comparisons, invalid-input rollback and installed-wheel tests |
| Tracking quality | Held-out detection recordings, declared calibration split, identity and coverage metrics, difficult crossings and occlusions |
| Sensor usefulness | Raw/EMA/Kalman comparisons against an independent reference, noise and response-delay metrics, explicit units and missing-data behavior |
| Performance | Complete component timing, output parity, raw samples, source/build versions and comparison with an optimized native baseline |
| Footprint | Native and Python deployment measurements reported separately; memory at different object counts and on intended edge hardware |
| Distribution | Versioned source and wheels, licenses, reproducible installation instructions and successful platform checks |

Synthetic demonstrations verify controlled behavior. They do not replace held-out recordings, hardware measurements or application validation.

## Next work

1. Add an external evaluation harness for standard detection formats and TrackEval-compatible output. Keep annotations out of association and parameter tuning on held-out data.
2. Publish ARM and x86-64 measurements using the same replay inputs and complete output contract. Include dense scenes and long runs when evaluating capacity and latency tails.
3. Measure the persistent API's remaining conversion/allocation costs and the tracker's dense assignment workspace before introducing additional concurrency or dependencies.
4. Add examples for real sensor logs with acquisition timestamps, raw values, validity and an independent reference. Evaluate rejection recovery and real process transitions explicitly.
5. Produce a versioned community release after the documented behavior, installation and reproducibility checks pass.

Additional filter families, appearance models, automatic covariance adaptation and embedded static-matrix support require separate designs and evidence. No schedule or performance guarantee is attached to these proposals.

## Application boundary

Protocol clients, video decoders, neural runtimes and application-specific workflow inference belong in adapters or applications. A small shared core lets users choose those dependencies independently and scale separate streams according to their infrastructure.

See [Contributing](../CONTRIBUTING.md) for useful bug reports, reproducible performance submissions and new-model proposals.
