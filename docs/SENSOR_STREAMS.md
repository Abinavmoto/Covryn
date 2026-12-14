# Scalar sensor streams and explicit reacquisition

`ScalarSensorFilter` combines the Rust linear filter with event timestamps,
observation-age diagnostics and an optional reacquisition policy. It is intended
for a single numerical channel, such as pressure, temperature or flow, when a
scalar random-walk model is appropriate.

The adapter distinguishes a missing reading, a rejected reading, an accepted
correction and an explicit reinitialization. A consumer can therefore identify
a stale estimate even while new measurements continue arriving. Recovery is
disabled by default and every applied recovery remains visible in the result.

For general state and measurement matrices, use
[`StreamingKalmanFilter`](STREAMING.md). For the real-data evaluation that
motivated these diagnostics, see [the SKAB study](IIOT_SKAB.md). The scalar
reacquisition rule is a separate application policy; the earlier SKAB results
do not establish its accuracy.

## Quick start

All times below are event timestamps in seconds, and all readings are pressure
in kPa. Parameter values are illustrative application settings.

```python
from filterpy_rust import ReacquisitionPolicy, ScalarSensorFilter

sensor = ScalarSensorFilter(
    process_variance_rate=0.002,  # kPa squared per second
    measurement_variance=0.04,    # kPa squared, not standard deviation
    stale_after_s=2.0,
    max_mahalanobis_squared=9.0,
    recovery=ReacquisitionPolicy(
        min_rejections=5,
        min_duration_s=2.0,
        max_gap_s=0.75,
        max_measurement_span=0.5,  # kPa
    ),
)

for timestamp, reading in [(0.0, 50.0), (0.5, 50.02), (1.0, None)]:
    result = sensor.observe(timestamp, reading)
    print(
        result.estimate,
        result.update_status,
        result.health.freshness,
        result.health.estimate_age_s,
        result.recovery_action,
    )

# Inspect age at a later time without predicting or advancing the event clock.
health = sensor.health_at(3.0)
assert health.freshness == "stale"
```

Omit `recovery` to retain ordinary gated behavior with age diagnostics. Omit
`max_mahalanobis_squared` to disable gating as well. Recovery configuration
requires an enabled gate. A gate threshold is a model-consistency setting;
it does not identify which rejected readings are sensor faults.

## Model, initialization and time

The model is `F = H = 1`, with `Q = process_variance_rate * dt` and
`R = measurement_variance`. For measurements in unit U, the variance rate has
units U²/s, `P/Q/R` have units U², and `max_measurement_span` has units U.

The first finite reading initializes `x = reading` and `P = R`. That reading is
consumed once; the adapter does not then correct the initialized state with the
same reading. Missing input before initialization returns no estimate or
variance. Initializing from a reading records incorporation of that observation
but is not an accepted Kalman correction.

After initialization, every successful `observe()` advances the model using
elapsed event time. `None` skips correction while process variance accumulates.
No missing samples are invented. A scalar random-walk prediction holds its mean;
the variance can increase during the gap.

Timestamps must be finite and strictly increasing. Readings must be finite or
`None`; NaN is not a missing-value sentinel. The adapter does not read a clock,
sort late arrivals or convert time units. Use a consistent time domain. Record
acquisition, arrival and processing times separately when their differences
matter: the ages below do not measure network or computation latency.

`observe()` is atomic across prediction, correction/reinitialization and health
metadata. An invalid input or numerical failure leaves the whole adapter
unchanged. A failed call can be retried at the same timestamp with valid input.

`health_at(timestamp_s)` requires a finite timestamp at or after the most recent
event. It evaluates age without changing the state, covariance or event clock.
Consequently a future health query does not prevent a subsequent observation
whose timestamp is later than the last event but earlier than that query.

## Output contract

`observe()` returns a frozen `SensorEstimate`. Its `estimate` and `variance` are
scalars or `None` before initialization. The input timestamp and measurement are
retained. Variance describes the assumed model and is not a claim of calibrated
physical uncertainty.

| Field | Meaning |
| --- | --- |
| `update_status` | `initialized`, `accepted`, `rejected` or `missing` |
| `mahalanobis_squared` | Pre-update NIS for an accepted/rejected observation; `None` for initialization or missing input |
| `recovery_action` | `none` or `reinitialized`, independently of the gate outcome |
| `recovery_reason` | `consistent_rejections` when reacquisition occurs; otherwise `None` |
| `recovery_rejections` | Number of confirming rejected observations for that recovery; zero otherwise |
| `estimate_age_before_update_s` | Age of the previously incorporated observation, evaluated at this event time |
| `health` | Immutable post-event `SensorHealth` diagnostics |

The health diagnostics use three different ages:

| Health field | Last event used as its reference |
| --- | --- |
| `observation_age_s` | Any finite observation, whether accepted or rejected |
| `accepted_update_age_s` | An ordinary accepted Kalman correction |
| `estimate_age_s` | An observation incorporated through initialization, correction or explicit reacquisition |

An unavailable reference produces `None`, never a fabricated zero age.
`freshness` is `unobserved` before an observation has been incorporated,
`stale` when `estimate_age_s >= stale_after_s`, and `fresh` otherwise. These
labels describe observation age, not a diagnosis of sensor condition.

`rejections_since_acceptance` counts rejected observations since the last
accepted correction. Missing input preserves this history without incrementing
it. Reinitialization also preserves it; the next ordinary accepted correction
clears it. `recovery_count` counts explicit reinitializations, excluding startup.

### Preserve recovery evidence

A reading may first fail the gate and then satisfy an explicitly enabled
reacquisition policy. Its result still has `update_status="rejected"` and the
original NIS. The separate action is `recovery_action="reinitialized"`.

That reinitialization sets `x` to the current reading and `P` to the configured
measurement variance. The reading is not corrected a second time. Its
incorporation resets `estimate_age_s` to zero while `accepted_update_age_s`
retains the time since the last ordinary accepted correction.

Keep the original outcome, action, reason, pre-event age and post-event health
together when recording a replay. Looking only at the zero post-recovery age
would conceal how long the earlier estimate went without new incorporated data.

## Reacquisition policy

`ReacquisitionPolicy` requires all four fields; the library does not choose
thresholds for an instrument.

| Parameter | Requirement and interpretation |
| --- | --- |
| `min_rejections` | Integer at least two; minimum number of confirming rejected observations |
| `min_duration_s` | Finite, positive minimum elapsed time from first to current confirming observation |
| `max_gap_s` | Finite, positive maximum gap between adjacent confirming observations |
| `max_measurement_span` | Finite, positive maximum `max(readings) - min(readings)` within the confirming sequence |

Only adjacent rejected events provide confirmation. Their residuals must have
the same nonzero sign. A gap or measurement span exceeding its limit, or a
change in residual sign, starts a new candidate sequence at the current rejected
reading. A missing event or an accepted correction clears the candidate.

Both the count and duration requirements must be met. Gap and span values equal
to their configured limits are permitted. An isolated spike therefore cannot
trigger recovery, and missing time alone does not supply rejection evidence.
The candidate confirmation sequence is distinct from the longer
`rejections_since_acceptance` history.

The rule can accept a sustained biased sensor just as it can accept a sustained
process change. It provides an explicit, reproducible response to a selected
input pattern; it does not classify the cause. Select limits using instrument
behavior and the application's response budget, then evaluate them on data not
used to choose those limits. Retain raw measurements and evaluate model changes
or independent sensor evidence where the distinction matters.

## Runnable example and replay

```sh
python examples/iiot_recovery.py
python examples/iiot_recovery.py --output-dir /tmp/sensor-recovery
```

The deterministic 30-second example uses readings every 0.5 seconds, a fixed
small perturbation pattern, one +7 kPa spike at 5 seconds, a +3 kPa level change
at 12 seconds and missing readings during `[18, 23)` seconds. Two independent
estimators receive exactly the same timestamp/reading pairs: one has gating
only, and one additionally enables the policy shown above.

The default command prints a JSON summary. The optional output directory holds:

- `recovery_replay.jsonl`: raw input, reporting-only reference/event labels and
  the complete output from both estimators for each event.
- `recovery_manifest.json`: model/policy settings, units, trace specification,
  package version and a configuration SHA-256.
- `recovery_summary.json`: status counts, freshness counts, age maxima and
  detailed recovery events.

Reference values are available only to reporting code. Replaying the estimators
uses `timestamp_s` and `measurement_kpa` in file order. Record the exact software
revision and dependency versions for a deployment replay as well; the package
version and configuration hash alone do not identify every implementation detail.
Cross-platform bitwise identity is not promised.

This constructed example demonstrates the API's state transitions. It is not a
field accuracy, anomaly-classification or throughput benchmark. In particular,
the reported first 90-percent step crossing is descriptive and is not settling
time. The original [SKAB evaluation](IIOT_SKAB.md) remains a separate study. The
[recovery development replay](IIOT_RECOVERY.md) applies this adapter to the
previously inspected temperature failure and retains the ordinary-filter comparison.

## Rust API

```rust,no_run
use filterpy_rust_core::{
    FilterError, ReacquisitionPolicy, ScalarSensorConfig, ScalarSensorFilter,
};

fn main() -> Result<(), FilterError> {
    let mut sensor = ScalarSensorFilter::new(ScalarSensorConfig {
        process_variance_rate: 0.002,
        measurement_variance: 0.04,
        stale_after_s: 2.0,
        max_mahalanobis_squared: Some(9.0),
        recovery: Some(ReacquisitionPolicy {
            min_rejections: 5,
            min_duration_s: 2.0,
            max_gap_s: 0.75,
            max_measurement_span: 0.5,
        }),
    })?;
    println!("{:?}", sensor.observe(0.0, Some(50.0))?);
    println!("{:?}", sensor.observe(0.5, None)?);
    println!("{:?}", sensor.health_at(3.0)?);
    Ok(())
}
```

`SensorEstimate`, `SensorHealth` and the status/action enums are available from
the crate root. The adapter uses the existing dense `f64` Kalman implementation
and `std`. Atomic observation processing may allocate and copy small state; it
does not provide allocation-free or hard real-time execution guarantees.
