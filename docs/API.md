# API guide

Covryn exposes a Python interface for NumPy-based applications and a native Rust interface using nalgebra. See [Installation](INSTALLATION.md) for setup and [Compatibility](COMPATIBILITY.md) for numerical requirements.

For the additive APIs, see [persistent streaming estimation](STREAMING.md) and
[multi-object tracking](MULTI_OBJECT_TRACKING.md). `StreamingKalmanFilter` uses
owned native state and copied properties; `KalmanFilter` below preserves mutable
NumPy attributes. `MultiObjectTracker` consumes detections from an existing model.

## Python: batch filtering

Submit a complete sequence to `batch_filter` to run the filtering loop in Rust. The following example estimates position and velocity from a scalar position sensor:

```python
import numpy as np
from covryn import Q_discrete_white_noise, batch_filter, rts_smoother

F = np.array([[1.0, 1.0], [0.0, 1.0]])
Q = Q_discrete_white_noise(dim=2, dt=1.0, var=0.01)
H = np.array([[1.0, 0.0]])
observations = [0.9, 2.2, None, 4.1, 4.8]

means, covariances, predicted_means, predicted_covariances = batch_filter(
    observations,
    x=np.array([0.0, 1.0]),
    P=np.eye(2) * 10.0,
    F=F,
    Q=Q,
    H=H,
    R=0.25,
)

print(means[:, 0])  # Estimated position; means has shape (5, 2).

smoothed_means, smoothed_covariances, gains, predictions = rts_smoother(
    means, covariances, F=F, Q=Q,
)
```

`None` skips correction for that time step while still allowing prediction. RTS smoothing uses later observations to revise earlier estimates and therefore operates on an available trajectory.

### `batch_filter`

```python
def batch_filter(
    zs, *, x, P, F, Q, H, R,
    alpha=1.0, update_first=False, B=None, us=None,
): ...
```

| Argument | Description |
| --- | --- |
| `zs` | `T` measurement vectors of size `M`; see accepted shapes below |
| `x` | Initial state, `(N,)` or `(N, 1)` |
| `P` | Initial state covariance, `(N, N)` |
| `F` | Fixed state transition, `(N, N)` |
| `Q` | Fixed process covariance, `(N, N)`, or a scalar times identity |
| `H` | Fixed measurement matrix, `(M, N)` |
| `R` | Fixed measurement covariance, `(M, M)`, or a scalar times identity |
| `alpha` | Fading-memory multiplier, finite and at least 1 |
| `update_first` | Apply correction before prediction when `True`; default is prediction before correction |
| `B`, `us` | Control matrix `(N, U)` and sequence `(T, U)`; supply both to apply controls |

Measurements accept `(T, M)`, `(T, M, 1)`, a scalar sequence for `M=1`, or a sequence with `None` for whole missing observations. For one control dimension, `us` also accepts a scalar sequence; `(T, U, 1)` is accepted for column controls.

The return value is a four-element tuple:

1. Posterior state means.
2. Posterior state covariances.
3. Predicted state means.
4. Predicted state covariances.

State output shapes follow `x`: `(T, N)` for flat input or `(T, N, 1)` for a column. Covariance outputs are `(T, N, N)`. The function does not mutate the supplied arrays.

## Python: incremental filtering

Use the class interface when measurements arrive one at a time:

```python
import numpy as np
from covryn import KalmanFilter, Q_discrete_white_noise

kf = KalmanFilter(dim_x=2, dim_z=1)
kf.x = np.array([0.0, 1.0])
kf.P = np.eye(2) * 10.0
kf.F = np.array([[1.0, 1.0], [0.0, 1.0]])
kf.Q = Q_discrete_white_noise(2, dt=1.0, var=0.01)
kf.H = np.array([[1.0, 0.0]])
kf.R = 0.25

for measurement in [0.9, 2.2, None, 4.1, 4.8]:
    kf.predict()
    kf.update(measurement)
    print(kf.x)
```

### Class methods

| Method | Description |
| --- | --- |
| `KalmanFilter(dim_x, dim_z, dim_u=0)` | Initialize model attributes and state snapshots |
| `predict(u=None, B=None, F=None, Q=None)` | Predict state/covariance; optional models override one call |
| `update(z, R=None, H=None)` | Incorporate one measurement or skip correction with `None` |
| `batch_filter(zs, us=None, update_first=False)` | Process a sequence using the instance's fixed model and update its state |
| `rts_smoother(Xs, Ps)` | Smooth filtered posteriors using the instance's `F` and `Q` |

Use `us` and `update_first` as keyword arguments to the class batch method. Its signature also accepts upstream per-step model and `saver` arguments for error reporting; they are unsupported in this version.

The constructor initializes `x` to a zero column vector, `P/F/Q/R` to identity matrices, `H` to zeros, `B` to `None`, and `alpha` to 1. Assign the measurement model and noise covariances appropriate for your system before filtering. Model attributes are NumPy arrays and may be edited in place; they are validated before computation.

### State and diagnostics

| Attribute | Meaning |
| --- | --- |
| `x`, `P` | Current state and covariance |
| `x_prior`, `P_prior` | Most recent prediction |
| `x_post`, `P_post` | Most recent posterior |
| `z`, `y` | Most recent observation and innovation/residual |
| `K`, `S` | Kalman gain and innovation covariance |
| `SI` | Innovation covariance inverse, computed on demand |
| `log_likelihood`, `likelihood`, `mahalanobis` | Diagnostics for the latest observed update; `None` before observation or after a missing update |

## Python: process noise and smoothing

```python
def Q_discrete_white_noise(
    dim, dt=1.0, var=1.0, block_size=1, order_by_dim=True,
): ...

def rts_smoother(Xs, Ps, *, F, Q): ...
```

The noise helper supports constant-velocity (`dim=2`), constant-acceleration (`dim=3`) and constant-jerk (`dim=4`) discrete models. `block_size` repeats independent coordinate blocks. For two coordinates with `dim=2`, `order_by_dim=True` uses `[x, x_velocity, y, y_velocity]`; `False` uses `[x, y, x_velocity, y_velocity]`.

RTS returns smoothed states, smoothed covariances, smoother gains and predicted covariances. States retain the input rank. Inputs must be filtered posteriors for the supplied fixed `F/Q`, without control inputs or fading-memory scaling.

## Native Rust

The crate re-exports `KalmanFilter`, `BatchResult`, `SmootherResult`, `FilterError`, `Innovation`, `UpdateStatus`, `UpdateOutcome`, `rts_smoother`, `q_discrete_white_noise` and `q_continuous_white_noise` at its root. Native filtering does not require Python. The optional `tracking` feature exposes tracker types in `filterpy_rust_core::tracking`.

```rust
use filterpy_rust_core::{q_discrete_white_noise, KalmanFilter};
use nalgebra::{DMatrix, DVector};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut filter = KalmanFilter::new(
        DVector::from_vec(vec![0.0, 1.0]),
        DMatrix::identity(2, 2) * 10.0,
        DMatrix::from_row_slice(2, 2, &[1.0, 1.0, 0.0, 1.0]),
        q_discrete_white_noise(2, 1.0, 0.01, 1, true)?,
        DMatrix::from_row_slice(1, 2, &[1.0, 0.0]),
        DMatrix::from_element(1, 1, 0.25),
    )?;

    filter.predict(None, None, 1.0)?;
    filter.update(Some(&DVector::from_vec(vec![0.9])))?;
    println!("position={}, velocity={}", filter.x()[0], filter.x()[1]);
    Ok(())
}
```

The constructor order is `x, p, f, q, h, r`. Model matrices are private and validated at construction; getters expose shared references. `set_process_model(f, q)` and `set_measurement_model(h, r)` validate and replace matrix pairs without changing dimensions. `predict(control, control_model, alpha)` accepts optional `u` and `B` together. `update(None)` skips correction. `innovation(z)` scores a candidate without mutation and `update_gated(z, threshold)` returns an explicit outcome. `innovation_summary(z)` returns `(NIS, log_likelihood)` without full output arrays; `update_gated_summary(z, threshold)` returns `(UpdateStatus, optional NIS)` while retaining the same update semantics and stored diagnostics. `reset(x, p)` retains models and clears diagnostics. Fallible operations return `Result<_, FilterError>`.

Native batch filtering takes:

```rust
filter.batch_filter(
    measurements,   // &[Option<DVector<f64>>]
    alpha,          // f64
    update_first,   // bool
    control_model,  // Option<&DMatrix<f64>>
    controls,       // Option<&[DVector<f64>]>
)?;
```

`BatchResult` contains `means`, `covariances`, `predicted_means` and `predicted_covariances` as vectors of nalgebra values. The entire batch commits only on success. `rts_smoother(xs, ps, f, q)` returns a `SmootherResult` with `means`, `covariances`, `gains` and `predicted_covariances`.

Run the checked-in example or generate the native API reference from the repository root:

```bash
cargo run --locked --release --example tracking
cargo doc --locked --no-default-features --open
```
