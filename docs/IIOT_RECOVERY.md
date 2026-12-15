# Scalar recovery: development replay

The scalar sensor adapter adds event-time health and explicit, opt-in
reacquisition. This report replays the temperature failure already inspected in
the [SKAB evaluation](IIOT_SKAB.md). It is a **development regression on known
data**, not a new holdout, a general accuracy study or a fault classifier.

The [protocol](../benchmarks/iiot_recovery_protocol.json),
[runner](../benchmarks/iiot_recovery.py) and
[complete result](../benchmarks/iiot_recovery_results.json) are versioned.
The original SKAB results and performance tables remain unchanged.

## Model and policy

The input is `valve1/0.csv`, motor `Temperature` in °C: 1,148 timestamped
observations. All three adapters receive the same timestamp/measurement pairs.
No anomaly or changepoint annotation enters an estimator.

The scalar model is `F=H=1`, `Q=q*dt`. R and q are inherited without retuning
from the previous study's normal-data calibration:

| Setting | Value |
| --- | ---: |
| Measurement variance R | 0.013934650377141266 °C² |
| Process variance rate q | 0.0013934650377141267 °C²/s |
| Gate threshold, when enabled | NIS 9 |
| Stale estimate age | 5 s |
| Minimum confirming rejections | 5 |
| Minimum confirmation duration | 3 s |
| Maximum adjacent confirmation gap | 2.5 s |
| Maximum confirming measurement span | 6 × √R, approximately 0.708 °C |

The confirmation limits are illustrative engineering settings declared before
this replay; the runner performs no parameter search. R is a variance proxy,
not independently calibrated sensor uncertainty.

The first observation initializes the scalar mean and variance once. A
confirmed recovery resets the mean to the current reading and variance to R,
without applying another correction. The result retains the original rejected
status and candidate NIS and separately records reinitialization. See
[Sensor streams](SENSOR_STREAMS.md) for the complete API contract.

## Observed behavior

| Metric | Ordinary Kalman | Gate only | Gate with explicit reacquisition |
| --- | ---: | ---: | ---: |
| Maximum estimate age after an event | 0 s | 245 s | 5 s |
| Maximum estimate age before processing an event | 2 s | 246 s | 6 s |
| Maximum accepted-correction age after an event | 0 s | 245 s | 6 s |
| Events ending with a stale estimate | 0 | 231 | 1 |
| Explicit reinitializations | 0 | 0 | 1 |
| Next-recorded-observation forecast RMSE | 0.111423 °C | 1.099664 °C | 0.117691 °C |

The forecast metric uses 1,090 observations after the first 60 recorded seconds.
Because F=1, each forecast is the previous posterior mean, captured before the
current observation is incorporated. Its horizon follows the recorded interval.
The recorded values are not clean physical-state truth.

Reacquisition interrupts the prolonged rejection episode in this recording.
The ordinary ungated filter still has slightly lower forecast RMSE. The result
supports explicit recovery and observability for an application that chooses
gating; it does not establish that adding a gate improves this signal.

The three age metrics remain distinct. Reinitialization incorporates a new
reading, so estimate age becomes zero. It is not an accepted Kalman correction,
so accepted-correction age retains the earlier history. Pre-event age records
how old the previous estimate was before recovery. These seconds are observation
ages, not execution times or network delays. The observed five-second maximum
is not a guaranteed bound; at the configured inclusive threshold, five seconds
is still stale.

## Controlled behavior

The [synthetic example](../examples/iiot_recovery.py) uses a fixed perturbation
pattern, an isolated +7 kPa spike, a +3 kPa level change and a five-second missing
interval. Its policy differs from this SKAB protocol and is declared in the
example configuration.

Both methods reject the isolated spike without reinitializing. The opted-in
adapter records one reinitialization two seconds after the constructed step.
Missing observations supply no confirmation evidence and still produce stale
health. These are known-input API demonstrations, not field validation.

The policy can also reinitialize from a persistent sensor bias. It cannot
identify the physical cause of a consistent sequence. Raw readings, the original
rejection and the recovery action remain available. The next accuracy evaluation
requires new observations and an independently declared selection/evaluation
split.

## Reproduce

From a source checkout with the current package installed:

```sh
python -m pip install '.[test]'
python examples/iiot_recovery.py
python benchmarks/iiot_recovery.py --download --archive data/skab-v1.zip --output-dir benchmark-output/recovery
```

Add `--export-replay` to write local per-event audit records. Add `--plot` after
installing optional matplotlib to create the comparison figure. External
measurements and derived figures are not bundled into the software package.

The result records archive, original calibration, source and installed-extension
hashes. Its base commit identifies the preceding evaluation branch; source
hashes identify the measured working files. Reproduce with numerical tolerances;
cross-platform bitwise identity is not promised.

## Verification and performance scope

The release wheel passes the complete 104-test Python suite against both
FilterPy 1.4.5 and 2.0.0. There are 16 new Python tests and 17 new Rust tests for
the scalar adapter. Native checks pass with Rust 1.87: 41 tests without default
features and 53 with tracking enabled. See the
[verification record](../verification/sensor_checks.json).

The adapter stages each observation on a cloned scalar filter to make the
whole event atomic on error. It also returns additional health and audit data.
Its output contract differs from the older streaming benchmarks. No new timing
or memory result is claimed, and the previous speed ratios must not be applied
to this adapter without measurement.

## Dataset attribution

SKAB is by Iurii D. Katser and Vyacheslav O. Kozitsin (2020),
[Kaggle version 1](https://www.kaggle.com/datasets/yuriykatser/skoltech-anomaly-benchmark-skab),
DOI 10.34740/KAGGLE/DSV/1693952. Kaggle lists AGPL-3.0 and the
[upstream repository](https://github.com/waico/SKAB) identifies GPL-3.0.
External data and derived traces are not represented as MIT software. The
implementation adds no copied upstream algorithm code.
