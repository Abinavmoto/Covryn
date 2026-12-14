# Streaming estimation

`StreamingKalmanFilter` keeps a linear filter's state in Rust between calls.
It is intended for ongoing streams where the application needs current state
and covariance rather than a complete history. The mutable `KalmanFilter`
interface remains available for the documented FilterPy-compatible workflow.

## Choose an interface

| Interface | State ownership | Model changes | Output |
| --- | --- | --- | --- |
| `KalmanFilter` | Mutable NumPy attributes | In-place edits or per-call overrides | FilterPy-style attributes |
| `StreamingKalmanFilter` | Native Rust state | Explicit validated setters | Copied properties and explicit update results |
| `batch_filter` | Native loop over a supplied sequence | Fixed model for the call | Four full histories |
| `MultiObjectTracker` | Native state per track | Tracker configuration and elapsed time | Active track snapshots with local IDs |

The streaming interface copies constructor and setter inputs. Properties such
as `x`, `P` and `F` return independent arrays. Editing a returned array is allowed
but does not change the filter. Properties cannot be reassigned. State snapshots
always use flat `(N,)` vectors, including when the constructor receives `(N, 1)`.

## Example: irregular measurement intervals

```python
import numpy as np
from filterpy_rust import StreamingKalmanFilter, Q_continuous_white_noise

kf = StreamingKalmanFilter(
    x=[0.0, 1.0], P=np.eye(2) * 4.0,
    F=np.eye(2), Q=np.zeros((2, 2)), H=[[1.0, 0.0]], R=0.25,
)

previous_time = 0.0  # The initial state is defined at this time.
for timestamp, observation in [(0.1, 0.12), (0.3, None), (0.7, 0.69)]:
    dt = timestamp - previous_time
    if not np.isfinite(timestamp) or dt <= 0:
        raise ValueError("timestamps must be finite and strictly increasing")
    F = np.array([[1.0, dt], [0.0, 1.0]])
    Q = Q_continuous_white_noise(2, dt=dt, spectral_density=0.05)
    kf.set_process_model(F, Q)
    kf.predict()
    result = kf.update(observation)
    print(timestamp, result.status, kf.x, kf.P.diagonal())
    previous_time = timestamp
```

The filter does not read a clock or reorder measurements. The application owns
timestamp units, ordering, maximum acceptable age and the initial state's time.
Missing observations use `None`, never zero or NaN. Prediction through a gap is
an estimate under the model; it does not create an observed measurement.

## Python API

```python
StreamingKalmanFilter(*, x, P, F, Q, H, R)
filter.predict(*, u=None, B=None, alpha=1.0)
filter.update(z, *, max_mahalanobis_squared=None)  # UpdateResult
filter.innovation(z)                            # Innovation
filter.set_process_model(F, Q)
filter.set_measurement_model(H, R)
filter.reset(x, P)
filter.snapshot()
```

`P/Q/R` accept full square matrices or scalar multiples of identity. State and
measurement dimensions remain fixed. Control inputs require `u` and `B`
together. `alpha` is finite and at least one. Model covariance setters validate
symmetry and positive semidefiniteness before replacing either matrix. Ordinary
prediction/correction does not repeat those checks on unchanged models.

Each fallible mutation is atomic. A successful setter and a subsequent
prediction are two separate operations: an error in prediction does not undo
the earlier setter. Likewise a rejected correction does not undo a prediction
that already succeeded.

`reset(x, P)` retains the model, replaces current/prior/posterior state and
covariance, zeroes residual/gain/innovation covariance, and clears likelihood
diagnostics. Reset is an explicit application decision.

### Candidate innovation

`innovation(z)` computes diagnostics without changing any filter field:

\[
y=z-Hx,\qquad S=HPH^T+R,\qquad d^2=y^T S^{-1}y.
\]

The implementation uses a Cholesky solve. The returned `Innovation` contains
`residual`, `covariance`, `mahalanobis_squared` and `log_likelihood`. The squared
quantity is also called normalized innovation squared (NIS). It is different
from the legacy facade's `mahalanobis`, which is its square root.

This score is useful for inspecting proposed observations before correction.
A large value indicates disagreement with the current model and assumed
uncertainty. It does not establish a sensor fault or an incorrect detection.
Statistical threshold interpretations require suitable model/noise assumptions
and calibrated covariances.

### Optional gating

Gating is disabled by default. A finite, nonnegative
`max_mahalanobis_squared` rejects an observation only when `d²` is strictly
greater than the supplied threshold. Equality is accepted.

| `UpdateResult.status` | Effect | `mahalanobis_squared` |
| --- | --- | --- |
| `accepted` | Observation corrects state and covariance | Candidate NIS |
| `rejected` | Entire filter remains unchanged | Rejected candidate NIS |
| `missing` | Correction is skipped; current state becomes posterior | `None` |

On rejection, `snapshot()` still describes the prior accepted measurement.
Inspect the returned result or call `innovation(z)` for the rejected candidate.
After a missing update, residual is zero and likelihood/Mahalanobis are `None`;
gain and innovation covariance retain their previous measured values.

Hard rejection can also reject a genuine process change. Applications should
retain raw readings, monitor rejection sequences and define a recovery policy.
See the [industrial sensor example](IIOT.md), which makes that tradeoff visible.
This behavior is also discussed by [Berman, IEEE/ION PLANS 2014](https://www.ion.org/publications/abstract.cfm?articleID=11714).

## Continuous and discrete process noise

`Q_continuous_white_noise(dim, dt, spectral_density, block_size, order_by_dim)`
supports dimensions 2, 3 and 4. For a position/velocity state it produces

\[
Q=q\begin{bmatrix}dt^3/3 & dt^2/2\\dt^2/2 & dt\end{bmatrix}.
\]

For position in metres and time in seconds, `q` has units m²/s³. A scalar
random-walk sensor model instead uses `Q=q*dt`, with `q` in measurement-unit²/s.
The existing `Q_discrete_white_noise` uses a different discrete acceleration
model and a per-step variance. Do not substitute these parameter values for one
another. Both helpers match the documented FilterPy 1.4.5 formulas on tested
inputs; see [FilterPy's model documentation](https://filterpy.readthedocs.io/en/latest/common/common.html).

## Native Rust

`KalmanFilter` exposes the same native capabilities:

```rust,ignore
filter.set_process_model(f, q)?;
filter.predict(None, None, 1.0)?;
let candidate = filter.innovation(&measurement)?;
let outcome = filter.update_gated(Some(&measurement), Some(threshold))?;
filter.reset(initial_state, initial_covariance)?;
```

The public types `Innovation`, `UpdateStatus` and `UpdateOutcome` are exported
from the crate root. Existing `update()` remains an unconditional correction.

The core uses dense heap-allocated `f64` matrices and `std`. The persistent API
does not imply allocation-free operation, hard real-time guarantees, embedded
MCU support or neural inference. See [benchmarks](../BENCHMARKS.md) for measured
workloads and [tracking](MULTI_OBJECT_TRACKING.md) for the optional tracker.
