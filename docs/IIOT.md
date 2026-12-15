# Timestamped sensor estimation

The pressure example demonstrates causal estimation for a numerical sensor
stream. It retains every raw reading and compares an exponential moving average
(EMA), a linear Kalman filter, and the same filter with optional innovation
gating. Its data are fully synthetic: no instrument, production process, or
network connection is involved.

This is a useful pattern for slowly changing scalar measurements whose units,
sampling times, and uncertainty are known. It does not infer a sensor's health
or provide a process control policy.

For an evaluated real dataset, see [SKAB industrial sensor replay](IIOT_SKAB.md).
That study uses the same streaming API with observed database timestamps,
separate calibration/evaluation recordings, and explicit limits on what can be
claimed without a clean physical reference.

## Run the example

From a checkout with `filterpy-rust` installed:

```sh
python examples/iiot_sensor_stream.py
python examples/iiot_sensor_stream.py --output-dir /tmp/pressure-replay
```

The first command prints a JSON summary without writing files. The second also
writes `pressure_replay.csv` and `pressure_summary.json` to the requested
directory. `--seed` controls the reproducible synthetic trace. Other options
are `--process-noise-rate`, `--measurement-std`, `--ema-time-constant`, and
`--gate-threshold`; run with `--help` for their units.

The default trace lasts approximately 90 seconds, with sample intervals between
0.08 and 0.12 seconds. A known reference is used only to score estimates.

| Trace feature | Purpose |
| --- | --- |
| Gaussian measurement noise | Measure error on steady portions of the trace |
| Slow pressure rise from 10 to 20 seconds | Expose tracking lag |
| One additional +5 kPa reading near 25 seconds | Compare responses to an isolated extreme observation |
| Missing readings from 30 to 34 seconds, plus scattered gaps | Demonstrate prediction without correction |
| A genuine +1.5 kPa step at 45 seconds | Show that a gate can reject a real process change |

## Model and units

The state is pressure in kPa. The example uses a scalar random-walk model:

\[
x_k = x_{k-1} + w_k,\qquad z_k = x_k + v_k,
\]

with `F = H = [[1.0]]`, `Q = [[q * dt]]`, and `R = [[sigma**2]]`.

| Quantity | Meaning | Units |
| --- | --- | --- |
| `timestamp_s`, `dt` | Acquisition time and elapsed acquisition time | s |
| `x`, `z`, `sigma` | Pressure estimate, reading, measurement standard deviation | kPa |
| `P`, `Q`, `R` | State, process, and measurement covariance | kPa² |
| `q` | Random-walk process variance per unit time | kPa²/s |
| `mahalanobis_squared` | Normalized innovation squared (NIS) | Dimensionless |

`R` is a variance, not a standard deviation. The example knows the noise used
by its generator; a real application needs calibration data or defensible
instrument uncertainty. Choose `q` for the intended dynamics and evaluate it
on a separate interval. The script does not automatically identify either
parameter. Changing `--measurement-std` changes both simulated measurement
noise and the assumed `R`; it is not an experiment in misspecified `R`.

The broad initial prior is `x = 0 kPa`, `P = 10000 kPa²`, independent of the
reference and first observation. The first correction is therefore highly
responsive. Both Kalman variants use the same prior and observations.

For position and rate states, use the transition and process-noise model for
those units; scalar `q * dt` is insufficient for a multistate system.
`Q_continuous_white_noise` provides the supported continuous white-noise
models. Its spectral-density parameter has different units from the variance
in `Q_discrete_white_noise`; the
[FilterPy discretization source](https://filterpy.readthedocs.io/en/latest/_modules/filterpy/common/discretization.html)
documents these distinct constructions.

## Timestamps, missing input, and state ownership

`PressureEstimator.observe(timestamp_s, measurement_kpa)` is an application
adapter around `StreamingKalmanFilter`. It validates a finite, strictly
increasing timestamp and a finite reading or `None` before changing its model
or state. Duplicate or out-of-order timestamps raise `ValueError`. Sorting,
buffering, clock reconciliation, and replay of late observations belong to the
caller.

For each later timestamp the adapter recomputes `Q` from elapsed acquisition
time, calls `set_process_model(F, Q)`, and predicts. A missing reading then
calls `update(None)`: uncertainty grows with elapsed time without treating a
held previous value as a fresh measurement. In this scalar model the predicted
mean stays constant. The EMA also holds its value during gaps; its next update
uses `1 - exp(-elapsed / time_constant)`, where `elapsed` is time since its last
actual observation.

Use acquisition times to describe the physical process. If arrival and
processing delays matter, record their timestamps separately. The example's
observation ages are elapsed acquisition times; they are not measurements of
transport or computation latency. NIST's
[Dynamic Uncertainty Protocol for Digital Sensor Networks](https://www.nist.gov/publications/dynamic-uncertainty-protocol-digital-sensor-networks)
provides a practical reference for carrying timestamps, SI units, and
uncertainty with sensor measurements.

## Gating and its limits

The ordinary filter accepts every finite reading. The gated comparison rejects
a correction when its pre-update NIS exceeds `9.0`. In one dimension this is
a residual larger than three innovation standard deviations. The threshold is
an illustrative application setting; gating is disabled by default in the
library.

`update` returns `accepted`, `missing`, or `rejected`. Rejection leaves the
filter unchanged relative to its already completed prediction. The returned
NIS describes the candidate observation; stored diagnostics may still describe
the previous accepted correction. Neither outcome identifies a sensor fault.

A gate can protect an estimate from the injected spike while delaying the real
step. Repeated rejection can also prevent recovery when a model is wrong;
[Berman's outlier-rejection study](https://www.ion.org/publications/abstract.cfm?articleID=11714)
analyzes that failure mode. The example exposes rejection runs and accepted
observation age rather than silently resetting. Applications need an explicit
policy for model changes, stale estimates, operator review, or deliberate
`reset(x, P)` based on their own requirements.

## Read the results

The CSV retains `measurement_kpa` and the scoring-only `reference_kpa`.
Each Kalman variant adds an estimate, variance, status, NIS, rejection count,
and two ages:

| Output | Interpretation |
| --- | --- |
| `last_observation_age_s` | Time since any nonmissing reading, including a rejected one |
| `last_accepted_observation_age_s` | Time since an accepted correction |
| `variance_kpa2` | Uncertainty implied by the assumed filter model |
| `consecutive_rejections` | Rejected observations since the last accepted correction; missing rows do not clear the count |

The JSON reports common-observation RMSE, including the spike, and separate
steady-window RMSE, bias, and error standard deviation. It also reports errors
during gaps for estimators that produce a value there. Raw readings have no
estimate at a missing timestamp.

For the genuine step, inspect error over the first two seconds and the first
crossing of 90% of the true jump. That crossing is not settling time, and noise
can cause an early crossing. A smoother trace alone does not establish a
better estimate: reduced steady noise can come with unacceptable response
delay.

The reported fraction within `1.96 * sqrt(P)` is empirical coverage of this
trace. The ramp, step, and spike deliberately challenge the random-walk and
Gaussian assumptions, so it is not a guarantee of 95% coverage. Consistency
tests should also use a model-matched simulation and separate real data;
[Piché's study of online Kalman consistency tests](https://researchportal.tuni.fi/en/publications/online-tests-of-kalman-filter-consistency/)
explains the role of NIS when reference truth is unavailable. Assess pre-gate
innovations: selecting only accepted residuals changes their distribution.

This example measures estimation behavior. It is not a hardware or throughput
benchmark. Replacing the scalar model requires domain knowledge: bias drift,
nonlinear measurements, changing operating modes, and vibration features may
need different states or methods. Keep raw measurements available for that
analysis.
