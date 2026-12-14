# Motion estimation from detections

FliterRs can estimate position, velocity and uncertainty from a chronological stream of detection coordinates. The [streaming example](../examples/detection_stream.py) consumes observations of **one object whose identity has already been assigned upstream**. It demonstrates variable sample intervals, prediction through missing observations, and innovation gating.

The example accepts numeric measurements. Neural inference, video decoding, association, track IDs and track lifetime management belong to the application.

## Run the example

Install the package from the checkout as described in [Installation](INSTALLATION.md), then run:

```bash
python examples/detection_stream.py
python examples/detection_stream.py --output-dir output/detections
```

The default stream contains 120 synthetic observations with a fixed seed, irregular timestamps, Gaussian measurement noise, four missing observations and one deliberately displaced measurement. The underlying path has constant velocity. Reference coordinates are generated separately for evaluation and never enter the filter.

The command prints JSON. With `--output-dir`, it also writes:

- `detection_stream.csv`: original measurements and references, estimated position/velocity, position covariance, update status and pre-update squared Mahalanobis distance.
- `detection_stream.json`: source information, model parameters, status counts and reference-error metrics.

An outlier remains in the CSV with its original coordinates and `rejected` status. A missing observation has blank coordinate fields and `missing` status. Zero is a valid coordinate. The first observation is marked `initialized` because it establishes position rather than being corrected twice.

The script reports estimation errors, not detector accuracy, tracking identity metrics or pipeline throughput. Its synthetic motion and noise assumptions are controlled; results do not establish performance on a particular detector or camera.

## Replay external measurements

Prepare one already-associated trajectory in CSV form:

```csv
timestamp_s,x_px,y_px
0.00,100.0,200.0
0.07,101.4,199.5
0.15,,
0.24,181.0,140.0
0.32,105.9,197.9
```

```bash
python examples/detection_stream.py \
  --input-csv observations.csv \
  --measurement-std-px 2.0 \
  --acceleration-spectral-density 4.0 \
  --initial-velocity-std-px-s 30.0 \
  --gate-threshold 9.210340371976184 \
  --output-dir output/detections
```

| Column | Requirement | Meaning |
| --- | --- | --- |
| `timestamp_s` | Required | Finite time in seconds, strictly increasing |
| `x_px`, `y_px` | Required headers | Associated object's observed center in image pixels; both values present or both blank |
| `reference_x_px`, `reference_y_px` | Optional paired headers | Independent reference position for scoring; both values present or both blank per row |

All supplied coordinates must be finite. NaN and infinity are errors; use blank pairs for missing observations. Other columns are ignored. The output CSV retains this input schema, so it can be replayed with another configuration.

The first row must contain a measurement. Position is initialized from that row, velocity from zero, position variance from `measurement_std_px**2`, and velocity variance from `initial_velocity_std_px_s**2`. No future measurement or reference is used to initialize the state. The entire input is validated before a filter is constructed: empty streams, partial coordinate pairs, duplicate timestamps and reversed timestamps fail explicitly.

For boxes in a declared `(left, top, width, height)` convention, the observed center is `(left + width / 2, top + height / 2)`. Keep the coordinate frame and units consistent. Cropping, resizing and camera movement can change the apparent motion; account for those effects before choosing the model.

Do not combine different objects in this CSV. Reset or create a separate filter when upstream identity changes. The example has no mechanism to create identities, resolve ambiguous matches or expire a lost track.

## Model and elapsed time

The state is `[x, vx, y, vy]`, with positions in pixels and velocities in pixels per second. Each pair uses a constant-velocity transition:

$$
F_{\mathrm{axis}}(\Delta t)=
\begin{bmatrix}1 & \Delta t\\0 & 1\end{bmatrix}.
$$

The continuous white-acceleration model has spectral density `q` in pixels squared per second cubed:

$$
Q_{\mathrm{axis}}(\Delta t)=q
\begin{bmatrix}\Delta t^3/3 & \Delta t^2/2\\\Delta t^2/2 & \Delta t\end{bmatrix}.
$$

`Q_continuous_white_noise(2, dt=dt, spectral_density=q, block_size=2)` constructs the two independent blocks. Each observation interval replaces **both** `F` and `Q` before prediction. Missing observations still advance time and propagate uncertainty.

This spectral density is different from the per-interval variance used by `Q_discrete_white_noise`. The [FilterPy noise-model documentation](https://filterpy.readthedocs.io/en/latest/common/common.html) describes the two models. Select and calibrate a model that represents the expected motion.

Measurement covariance is `R = measurement_std_px**2 * I`. A raw detector confidence score is not a coordinate-error variance. If confidence-dependent noise is needed, estimate and validate that relationship on suitable reference data; this example uses a fixed coordinate-noise model.

## Inspect and gate a candidate

The streaming API exposes an innovation query that leaves state and covariance unchanged:

```python
# kf is a StreamingKalmanFilter whose state has been predicted to this timestamp.
candidate = kf.innovation([measured_x, measured_y])
print(candidate.residual, candidate.covariance)
print(candidate.mahalanobis_squared)

result = kf.update(
    [measured_x, measured_y],
    max_mahalanobis_squared=9.210340371976184,
)
print(result.status)  # "accepted" or "rejected"
```

For a missing observation, call `kf.update(None)` after prediction; the status is `missing`. A rejected or missing correction retains the predicted state. `update` also returns the candidate's `mahalanobis_squared`, or `None` when missing. Applications that only need the update decision can omit the separate innovation query and its extra computation.

The score is the normalized innovation squared (NIS):

$$
y=z-Hx,\qquad S=HPH^\mathsf{T}+R,\qquad
d^2=y^\mathsf{T}S^{-1}y.
$$

The default threshold is approximately `9.21034`, the 99th percentile of a chi-squared distribution with two degrees of freedom. That interpretation assumes calibrated Gaussian uncertainties and a suitable model. A different measurement dimension requires a different threshold. A large score can indicate an incorrect detection, an association error, real acceleration or a poorly tuned model; it does not identify the cause.

Use `--no-gating` to retain every available measurement for a comparison. Repeated rejection needs application-level handling. Predictions during prolonged missing data remain uncertain estimates, not new observations.

## Evaluate an integration

The example's position RMSE is `sqrt(mean(dx**2 + dy**2))`. Raw and filtered errors are compared on the same observed rows with valid references, including rejected raw observations. Error on rows with missing measurements is reported separately. When references are absent, error fields are `null`; update counts and scores remain available.

For real data, calibrate the noise model on recordings separate from evaluation. Compare measurement error, estimated-position error, valid measurements rejected and behavior during missing observations. A smooth trajectory alone does not establish better accuracy.

For a future complete-tracker evaluation, hold detections, association rules and lifecycle settings constant when comparing filter implementations. Measure association and identity quality alongside runtime. [TrackEval](https://github.com/JonathonLuiten/TrackEval) provides HOTA, IDF1 and CLEAR metrics. No TrackEval integration or dataset downloader is included in this example.

The [MOT17 archive](https://motchallenge.net/data/MOT17/) offers externally supplied benchmark data, but the submission/evaluation service is closed. Local evaluation is possible. MOTChallenge data is published under [CC BY-NC-SA 3.0](https://motchallenge.net/), independently of this library's MIT license; obtain data separately under its applicable terms. See [Datasets](DATASETS.md) for the distinction between filtering with supplied associations and evaluating a complete tracker.

## Related projects

[Ultralytics Inference](https://docs.ultralytics.com/inference/) provides Rust detector inference and complete tracking options. [Similari](https://github.com/insight-platform/Similari) provides Rust/Python tracking components including point and bounding-box filters, SORT and batch trackers. They address broader tracking workflows. FliterRs supplies a general linear-estimation API for applications that already produce measurements and need explicit model and uncertainty handling.
