"""Linear Kalman facade. See docs/COMPATIBILITY.md for exact boundaries."""
from __future__ import annotations

import math
import operator
import sys
import numpy as np

from . import _core


def _dim(value, name, allow_zero=False):
    try:
        result = operator.index(value)
    except TypeError as exc:
        raise ValueError(f"{name} must be an integer") from exc
    if isinstance(value, bool) or result < (0 if allow_zero else 1):
        raise ValueError(f"{name} must be {'nonnegative' if allow_zero else 'positive'}")
    return result


def _vector(value, n, name):
    value = np.asarray(value, dtype=np.float64)
    allowed = [(n,), (n, 1)]
    if n == 1:
        allowed.append(())
    if value.shape not in allowed:
        raise ValueError(f"{name} must have shape ({n},) or ({n}, 1)")
    return np.ascontiguousarray(value.reshape(n))


def _matrix(value, rows, cols, name, scalar=False):
    value = np.asarray(value, dtype=np.float64)
    if scalar and value.ndim == 0 and rows == cols:
        value = np.eye(rows, dtype=np.float64) * value
    if value.shape != (rows, cols):
        raise ValueError(f"{name} must have shape ({rows}, {cols})")
    return np.ascontiguousarray(value)


def _alpha(value):
    value = float(value)
    if not math.isfinite(value) or value < 1.0:
        raise ValueError("alpha must be finite and at least 1")
    return value


def _measurements(zs, m):
    if isinstance(zs, np.ndarray) and zs.dtype != object:
        values = np.asarray(zs, dtype=np.float64)
        if values.ndim == 1 and m == 1:
            values = values.reshape(-1, 1)
        elif values.ndim == 3 and values.shape[1:] == (m, 1):
            values = values.reshape(-1, m)
        if values.ndim != 2 or values.shape[1] != m:
            raise ValueError(f"zs must have shape (T, {m})")
        return np.ascontiguousarray(values), [False] * len(values)
    sequence = list(zs)
    missing = [value is None for value in sequence]
    if not sequence:
        return np.empty((0, m), dtype=np.float64), missing
    if not any(missing):
        return _measurements(np.asarray(sequence, dtype=np.float64), m)
    values = np.zeros((len(sequence), m), dtype=np.float64)
    for i, value in enumerate(sequence):
        if value is not None:
            values[i] = _vector(value, m, f"zs[{i}]")
    return values, missing


def _controls(B, us, steps, n):
    if B is None or us is None:
        return None, None
    b = np.asarray(B, dtype=np.float64)
    if b.ndim != 2 or b.shape[0] != n or b.shape[1] < 1:
        raise ValueError(f"B must have shape ({n}, dim_u), dim_u > 0")
    values = np.asarray(us, dtype=np.float64)
    k = b.shape[1]
    if values.ndim == 1 and k == 1:
        values = values.reshape(-1, 1)
    if values.ndim == 3 and values.shape[1:] == (k, 1):
        values = values.reshape(-1, k)
    if values.shape != (steps, k):
        raise ValueError(f"us must have shape ({steps}, {k})")
    return np.ascontiguousarray(b), np.ascontiguousarray(values)


def _run_batch(zs, *, x, P, F, Q, H, R, alpha=1.0, update_first=False, B=None, us=None):
    original = np.asarray(x)
    if original.ndim == 1:
        n, flat = len(original), True
    elif original.ndim == 2 and original.shape[1] == 1:
        n, flat = original.shape[0], False
    else:
        raise ValueError("x must have shape (N,) or (N, 1)")
    h = np.asarray(H, dtype=np.float64)
    if n < 1 or h.ndim != 2 or h.shape[0] < 1 or h.shape[1] != n:
        raise ValueError("H must have shape (M, N) with positive state and measurement dimensions")
    m = h.shape[0]
    observations, missing = _measurements(zs, m)
    # Keep the final diagnostic observation consistent with the owned native
    # input, even if another thread edits the caller's array while Rust runs.
    observations = observations.copy(order="C")
    b, controls = _controls(B, us, len(observations), n)
    result = _core.run_batch(
        _vector(x, n, "x"), _matrix(P, n, n, "P"),
        _matrix(F, n, n, "F"), _matrix(Q, n, n, "Q", scalar=True),
        _matrix(h, m, n, "H"), _matrix(R, m, m, "R", scalar=True),
        observations, missing, _alpha(alpha), bool(update_first), b, controls,
    )
    outputs = tuple(result[name] for name in
                    ("means", "covariances", "predicted_means", "predicted_covariances"))
    if flat:
        outputs = (outputs[0][..., 0], outputs[1], outputs[2][..., 0], outputs[3])
    return outputs, result, observations, missing


def batch_filter(zs, *, x, P, F, Q, H, R, alpha=1.0, update_first=False, B=None, us=None):
    """Run fixed-model filtering in Rust, returning all four batch arrays.

    ``zs`` is (T, M), or a sequence with ``None`` for whole missing observations.
    No NaN sentinel is used. Inputs are copied before the native loop releases
    the Python interpreter. Output state rank follows the rank of ``x``.
    Unlike FilterPy's module-level function, matrices are fixed and keyword-only.
    """
    return _run_batch(zs, x=x, P=P, F=F, Q=Q, H=H, R=R, alpha=alpha,
                      update_first=update_first, B=B, us=us)[0]


class KalmanFilter:
    """Mutable NumPy facade for the implemented linear FilterPy subset.

    Prediction and update calls validate the current model in Rust.
    ``batch_filter`` validates the fixed model once and processes the complete
    sequence in the native core. Model matrices and array shapes are described
    in the API reference.
    """
    def __init__(self, dim_x, dim_z, dim_u=0):
        self.dim_x = _dim(dim_x, "dim_x")
        self.dim_z = _dim(dim_z, "dim_z")
        self.dim_u = _dim(dim_u, "dim_u", allow_zero=True)
        n, m = self.dim_x, self.dim_z
        self.x = np.zeros((n, 1))
        self.P = np.eye(n)
        self.F = np.eye(n)
        self.Q = np.eye(n)
        self.H = np.zeros((m, n))
        self.R = np.eye(m)
        self.B = None
        self._alpha = 1.0
        self.x_prior, self.P_prior = self.x.copy(), self.P.copy()
        self.x_post, self.P_post = self.x.copy(), self.P.copy()
        self.y = np.zeros((m, 1))
        self.K = np.zeros((n, m))
        self.S = np.zeros((m, m))
        self.z = np.full((m, 1), None, dtype=object)
        self._log_likelihood = None
        self._mahalanobis = None
        self._smoothing_control_seen = False

    @property
    def alpha(self):
        return self._alpha

    @alpha.setter
    def alpha(self, value):
        self._alpha = _alpha(value)

    def _shape_state(self, value):
        value = np.asarray(value)
        return value.reshape(self.dim_x) if np.ndim(self.x) == 1 else value.reshape(self.dim_x, 1)

    @property
    def log_likelihood(self):
        return self._log_likelihood

    @property
    def likelihood(self):
        if self._log_likelihood is None:
            return None
        if self._log_likelihood > math.log(sys.float_info.max):
            return math.inf
        return max(math.exp(self._log_likelihood), sys.float_info.min)

    @property
    def mahalanobis(self):
        return self._mahalanobis

    @property
    def SI(self):
        """Inverse innovation covariance, computed on demand for inspection."""
        return np.linalg.inv(self.S)

    def predict(self, u=None, B=None, F=None, Q=None):
        n = self.dim_x
        b = self.B if B is None else B
        f = self.F if F is None else F
        q = self.Q if Q is None else Q
        control = None
        if u is not None and b is not None:
            b = np.asarray(b, dtype=np.float64)
            if b.ndim != 2 or b.shape[0] != n or b.shape[1] < 1:
                raise ValueError(f"B must have shape ({n}, dim_u), dim_u > 0")
            control = _vector(u, b.shape[1], "u")
            b = np.ascontiguousarray(b)
        else:
            b = None
        result = _core.predict_once(
            _vector(self.x, n, "x"), _matrix(self.P, n, n, "P"),
            _matrix(f, n, n, "F"), _matrix(q, n, n, "Q", scalar=True),
            self.alpha, b, control,
        )
        # Commit only after native validation and computation succeed.
        self.x = self._shape_state(result["x"])
        self.P = result["P"]
        self.x_prior, self.P_prior = self.x.copy(), self.P.copy()
        self._smoothing_control_seen |= control is not None

    def update(self, z, R=None, H=None):
        n, m = self.dim_x, self.dim_z
        if z is None:
            self.z = np.full((m, 1), None, dtype=object)
            self.y = np.zeros((m, 1))
            self.x_post, self.P_post = self.x.copy(), self.P.copy()
            self._log_likelihood = self._mahalanobis = None
            return
        h = self.H if H is None else H
        r = self.R if R is None else R
        observation = _vector(z, m, "z")
        result = _core.update_once(
            _vector(self.x, n, "x"), _matrix(self.P, n, n, "P"),
            _matrix(h, m, n, "H"), _matrix(r, m, m, "R", scalar=True), observation,
        )
        flat = np.ndim(self.x) == 1
        self.x = self._shape_state(result["x"])
        self.P = result["P"]
        self.x_post, self.P_post = self.x.copy(), self.P.copy()
        self.y = result["y"] if flat else result["y"].reshape(m, 1)
        self.S, self.K = result["S"], result["K"]
        self.z = observation.copy() if flat else observation.reshape(m, 1).copy()
        self._log_likelihood = result["log_likelihood"]
        self._mahalanobis = result["mahalanobis"]

    def batch_filter(self, zs, Fs=None, Qs=None, Hs=None, Rs=None, Bs=None,
                     us=None, update_first=False, saver=None):
        if any(item is not None for item in (Fs, Qs, Hs, Rs, Bs, saver)):
            raise NotImplementedError("batch_filter supports fixed F/Q/H/R/B only; per-step matrices and saver are not implemented")
        # Validate the facade's declared dimensions before a fresh native
        # instance can infer different dimensions from mutable attributes.
        _vector(self.x, self.dim_x, "x")
        _matrix(self.H, self.dim_z, self.dim_x, "H")
        outputs, result, observations, missing = _run_batch(
            zs, x=self.x, P=self.P, F=self.F, Q=self.Q, H=self.H, R=self.R,
            alpha=self.alpha, update_first=update_first, B=self.B, us=us,
        )
        if not len(observations):
            return outputs
        flat = np.ndim(self.x) == 1
        for name in ("x", "x_prior", "x_post"):
            setattr(self, name, result[name] if flat else result[name].reshape(self.dim_x, 1))
        for name in ("P", "P_prior", "P_post"):
            setattr(self, name, result[name])
        # A fresh native batch has no knowledge of diagnostics from an earlier
        # batch. Retain them if this chunk contains no observations at all.
        if not all(missing):
            self.K, self.S = result["K"], result["S"]
        self.y = (np.zeros((self.dim_z, 1)) if missing[-1]
                  else result["y"] if flat else result["y"].reshape(self.dim_z, 1))
        self.z = (np.full((self.dim_z, 1), None, dtype=object) if missing[-1]
                  else observations[-1].copy() if flat else observations[-1].reshape(self.dim_z, 1).copy())
        self._log_likelihood = result["log_likelihood"]
        self._mahalanobis = result["mahalanobis"]
        self._smoothing_control_seen |= self.B is not None and us is not None
        return outputs

    def rts_smoother(self, Xs, Ps, Fs=None, Qs=None, inv=None):
        if Fs is not None or Qs is not None or inv is not None:
            raise NotImplementedError("RTS supports fixed F/Q and the native innovation solve only")
        if self.alpha != 1.0 or self._smoothing_control_seen:
            raise NotImplementedError("RTS currently supports alpha=1 and trajectories without control inputs")
        return rts_smoother(Xs, Ps, F=self.F, Q=self.Q)


def rts_smoother(Xs, Ps, *, F, Q):
    """Fixed-model, uncontrolled Rauch–Tung–Striebel smoother (alpha=1).

    Inputs must be a filtered trajectory generated with these F/Q matrices,
    without controls or fading-memory covariance scaling. Returns smoothed
    states/covariances, gains and predicted covariances.
    """
    states = np.asarray(Xs, dtype=np.float64)
    flat = states.ndim == 2
    if states.ndim == 3 and states.shape[2] == 1:
        states = states[:, :, 0]
    if states.ndim != 2 or states.shape[1] < 1:
        raise ValueError("Xs must have shape (T, N) or (T, N, 1)")
    n = states.shape[1]
    covs = np.asarray(Ps, dtype=np.float64)
    if covs.shape != (len(states), n, n):
        raise ValueError("Ps must have shape (T, N, N)")
    result = _core.smooth(np.ascontiguousarray(states), np.ascontiguousarray(covs),
                          _matrix(F, n, n, "F"), _matrix(Q, n, n, "Q", scalar=True))
    means = result["means"][..., 0] if flat else result["means"]
    return means, result["covariances"], result["gains"], result["predicted_covariances"]
