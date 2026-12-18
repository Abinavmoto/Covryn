# Compatibility

The mutable compatibility facade implements the linear Kalman filtering subset below. The contract is based on **FilterPy 1.4.5**; CI runs the same supported-subset tests against **1.4.5 and 2.0.0** using an installed Covryn wheel. This is not full compatibility with either package. Existing benchmark results retain their explicitly stated reference version. The Python imports `covryn` and `filterpy_rust` expose identical objects and can be installed alongside `filterpy`. The [migration guide](NAMING.md) covers the new Python distribution and Cargo dependency names. The additive streaming and tracker APIs have separate contracts described below.

## Supported operations

| Operation | Behavior |
| --- | --- |
| `KalmanFilter(dim_x, dim_z, dim_u=0)` | Mutable NumPy state and model attributes; positive state/measurement dimensions |
| Prediction | `x = F x + B u`; `P = alpha² F P Fᵀ + Q`; finite `alpha >= 1` |
| Measurement update | Linear `H`, Cholesky innovation solve and Joseph covariance update |
| Per-call model overrides | `predict(u, B, F, Q)` and `update(z, R, H)`; stored model attributes remain unchanged |
| Scalar noise | Scalar `Q` and `R` expand to scaled identity matrices |
| Batch filtering | Fixed `F/Q/H/R/B`, optional per-step controls, predict-first or update-first order |
| Missing observations | `None` skips one complete measurement vector |
| RTS smoothing | Fixed `F/Q`, no controls, `alpha=1` |
| Process noise | Discrete and continuous white-noise helpers for dimensions 2, 3 and 4, repeated blocks and either state ordering |

All computations use dense `float64` matrices. The native Rust core uses `std` and heap-allocated `nalgebra::DMatrix`/`DVector` storage.

Common small dimensions use stack-backed temporary matrices internally. This
does not restrict public dimensions or remove validation. Cholesky solves,
Joseph covariance updates and failure atomicity apply to both optimized and
dynamic paths. Numerical equivalence remains tolerance-based.

## Shapes and state updates

Python states may have shape `(N,)` or `(N, 1)`. Batch state outputs preserve that choice, producing `(T, N)` or `(T, N, 1)`; covariance outputs have shape `(T, N, N)`.

Measurements may be arrays of shape `(T, M)` or `(T, M, 1)`, a scalar sequence when `M=1`, or a sequence containing `None`. Partial missing vectors and NaN sentinels are unsupported. A missing update sets the residual to zero, records the unchanged posterior, preserves `K` and `S`, and clears likelihood/Mahalanobis diagnostics. Missing `y` and `z` use column shape `(M, 1)`.

`batch_filter` returns posterior means, posterior covariances, predicted means and predicted covariances. With `update_first=True`, each update precedes its prediction and the live filter ends at the final prediction. Empty batches leave the class instance unchanged.

The Python control term is applied when both `B` and `u`/`us` are supplied. The Rust API requires both control arguments or neither. A failed native calculation or batch does not commit partial state changes to the class instance.

The compatibility facade's model attributes can be edited in place. Individual `predict` and `update` calls therefore construct and validate a native model for each call. Batch filtering validates the fixed model once and runs the sequence in Rust. The native Rust object retains its validated model and supports explicit transactional setters.

## Additive streaming and tracking APIs

`StreamingKalmanFilter` owns its state in Rust. Properties return writable
independent snapshots; editing them does not modify the filter. Explicit model
setters preserve dimensions and validate pairs before replacing them. It returns
flat state vectors and requires both control arguments together. These semantics
are deliberately separate from the mutable facade.

`innovation(z)` is nonmutating. Gating is optional and compares squared
Mahalanobis distance with an explicit threshold. Rejection preserves all fields;
any earlier successful prediction remains committed. See [Streaming](STREAMING.md).

`update_into` and `copy_state_into` accept preallocated writable C-contiguous
`float64` output buffers. They copy values and do not expose internal memory.
Failures leave outputs and filter state unchanged; existing copied properties
and `update` return semantics are preserved.

`MultiObjectTracker` is a detector-independent tracker, not a FilterPy-compatible
API. It associates timestamped boxes, manages local IDs, returns explicit
tentative/predicted flags, and enforces configured capacities. It has no neural
inference or appearance-based re-identification. Rust users enable the optional
`tracking` feature; standard Python wheels include it. See [Tracking](MULTI_OBJECT_TRACKING.md).

Confidence-based association is opt-in through `TwoStageConfig`. Omitting it
preserves the original single-stage policy. Weak detections can maintain an
unmatched confirmed active track but cannot create or reactivate a track.
Confirmed lost tracks are retained for a bounded interval and require strong
detections satisfying class, motion and overlap gates to reactivate.

## Numerical requirements

- Model matrices, states and observations must be finite and have compatible dimensions.
- `P`, `Q` and `R` must be symmetric and positive semidefinite; zero and singular covariances are accepted at model construction.
- Covariance validation normalizes by matrix magnitude and uses tolerance `128 * f64::EPSILON * dimension`. Accepted roundoff-sized asymmetry is symmetrized, and accepted negative eigenvalues within that tolerance are projected to zero.
- Each observed innovation covariance `S = H P Hᵀ + R` must be positive definite. Singular updates raise an error; the solver adds no jitter and uses no pseudoinverse.
- Noise helpers require nonnegative finite `dt` and variance, a positive block size, and dimension 2, 3 or 4.

The Rust core returns `FilterError` for validation and numerical failures; Python exposes these as `ValueError`. Python argument conversion can also raise `TypeError` or `OverflowError`. Numerical results are compared within tolerances; bit-for-bit equivalence is not part of the API.

## Diagnostics and smoothing

`log_likelihood`, `likelihood` and `mahalanobis` are `None` before an observation and after a missing one. Likelihood underflow is clamped to the minimum positive normal `float64`; density overflow returns `inf` while preserving the finite log-likelihood. The read-only `SI` property computes `inv(S)` for inspection and can raise `numpy.linalg.LinAlgError` when `S` is singular, including before the first observed update.

RTS inputs must be filtered posteriors from the supplied fixed, uncontrolled model with `alpha=1`. The class method rejects non-unit alpha and an instance that has previously processed controls. The standalone function cannot infer the input trajectory's model history. Each RTS predicted covariance must be positive definite. Its final gain is zero, and its final returned predicted covariance equals the terminal filtered covariance, following FilterPy's return convention.

## API differences

The module-level `batch_filter` takes fixed matrices as keyword-only arguments. The class batch method rejects per-step `Fs/Qs/Hs/Rs/Bs` and `saver` with `NotImplementedError`. RTS likewise rejects per-step models and custom inverse hooks.

Other FilterPy filter families, nonlinear callbacks, steady-state/correlated/sequential update variants, plotting and serialization helpers are outside this version's API. The supported interfaces are listed in the [API guide](API.md).

The [verification record](../verification/README.md) and [CI workflow](https://github.com/Abinavmoto/Covryn/actions/workflows/ci.yml) document the tested environments and numerical checks.
