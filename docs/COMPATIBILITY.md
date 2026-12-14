# Compatibility contract — version 0.1.0

The numerical reference is **FilterPy 1.4.5**. This is a supported subset, not compatibility with every FilterPy API.

| Area | Support and conditions |
| --- | --- |
| Linear filter | Nonzero dynamic state/measurement sizes; dense f64 matrices |
| Python constructor | KalmanFilter(dim_x, dim_z, dim_u=0); mutable NumPy model attributes |
| Prediction | x = F x + B u; P = alpha² F P Fᵀ + Q; finite alpha >= 1 |
| Update | Linear H; Cholesky innovation solve; Joseph covariance update |
| Per-call overrides | Python predict(u,B,F,Q), update(z,R,H); stored models unchanged |
| Scalar Q/R | Expanded to a scaled identity |
| State rank | (N,) or (N,1); batch output state rank follows x |
| Measurements | Dense (T,M)/(T,M,1); scalar sequence for M=1; sequence with None |
| Missing observation | Skip whole vector; preserve K/S; zero residual; update posterior snapshots |
| Batch | Fixed F/Q/H/R/B, optional controls, both update orders |
| Batch return | Means, posterior covariances, predicted means, predicted covariances |
| Update-first | Final live state is the last prediction, matching FilterPy |
| RTS | Fixed F/Q, alpha=1, no controls; four outputs following FilterPy |
| Q helper | Discrete white noise, dimensions 2/3/4, repeated blocks and both orderings |
| Errors | Invalid models/numerical failures are explicit; no partial state commits |

Each individual Python predict/update constructs a validated native model to respect in-place NumPy attribute edits. This costs validation and allocations. The batch API is the primary performance interface; the direct Rust object retains its model.

## Explicit differences

- Import as `filterpy_rust`; the package never overwrites `filterpy`.
- The module-level batch function uses keyword-only fixed matrices, unlike upstream's module-level signature.
- The class batch method rejects Fs/Qs/Hs/Rs/Bs and Saver with `NotImplementedError`.
- Covariances must be finite, symmetric and positive semidefinite. Validation normalizes matrix magnitude and uses tolerance `128 * f64::EPSILON * dimension`. Roundoff-sized asymmetry is symmetrized; accepted tiny negative eigenvalues are projected to zero. Larger inconsistencies are rejected.
- Innovation S must be positive definite. A Cholesky solve replaces the explicit inverse. Singular updates fail; no jitter, pseudoinverse or Python fallback is silently applied.
- Failed batches preserve the complete pre-call state. FilterPy may leave partial state on failure.
- NaN/Inf are errors. Use None for a whole missing measurement; selectively missing channels are unsupported.
- Likelihood/Mahalanobis are None before a successful observation and after a missing one. K/S retain their last measured values. The missing y/z shape follows the reference's column convention.
- SI is computed on demand in Python for inspection after a valid update; it is not a writable inverse hook.
- Overflowing probability density is represented as likelihood=inf with finite log-likelihood. Tiny likelihood is clamped to the minimum normal float, matching upstream's underflow convention.
- RTS inputs must come from the supplied fixed, uncontrolled model with alpha=1. The class rejects known control history and alpha!=1; standalone smoothing cannot verify the trajectory's provenance. Per-call changing model overrides are not automatically tracked for smoothing.
- Noise helpers reject negative dt/variance, zero block size, invalid dimensions and overflow.
- Numerical equality is tested within tolerances, not promised bit-for-bit.

## Not implemented

EKF/UKF, ensemble/particle/IMM/H-infinity filters, square-root/information filters, steady-state/correlated/sequential updates, g-h/least-squares/discrete-Bayes functions, time-varying batch models, nonlinear callbacks, custom inverse hooks, Saver, upstream plotting/serialization APIs, mutable native-model setters and upstream-wide test-suite compatibility.

No no_std, allocation-free, hard real-time, microcontroller, GPU, functional-safety or regulated-deployment qualification is claimed. Matrices are dynamically allocated.

## Verification limits

Tests use released FilterPy plus independent scalar calculations and covariance invariants. They are representative checks, not a proof for all inputs. Ill-conditioned models require their own accuracy evaluation. The [verification report](../verification/README.md) records completed local and cross-platform checks; the [Actions results](https://github.com/Abinavmoto/FliterRs/actions/workflows/ci.yml) identify the tested commit and outcome of each wheel build.

For the diagnostic oracle, FilterPy 1.4.5 receives its supported flat state form. Its Mahalanobis property converts a one-element matrix to float for column states, which newer NumPy rejects. The candidate is still tested with column states against the real upstream flat-state result; no reference algorithm or tolerance is changed.
