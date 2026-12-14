"""Persistent linear estimation with owned native state and explicit model changes."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from . import _core
from .kalman import _alpha, _matrix, _vector


@dataclass(frozen=True)
class Innovation:
    """Candidate diagnostics; querying them does not change the filter.

    ``mahalanobis_squared`` is the normalized innovation squared (NIS),
    not its square root. Array values are independent snapshots.
    """

    residual: np.ndarray
    covariance: np.ndarray
    mahalanobis_squared: float
    log_likelihood: float


@dataclass(frozen=True)
class UpdateResult:
    """Correction outcome. Rejection leaves the entire filter unchanged.

    Missing observations have no NIS. A rejected observation's NIS describes
    disagreement with the model; it does not identify a sensor fault.
    """

    status: Literal["accepted", "rejected", "missing"]
    mahalanobis_squared: float | None


class StreamingKalmanFilter:
    """Linear Kalman filter whose state persists in Rust between calls.

    The constructor copies ``x/P/F/Q/H/R``. Use explicit setters to change
    models: editing inputs or returned properties cannot change native state.
    State vectors are returned as flat arrays even for column-vector inputs.
    The existing mutable ``KalmanFilter`` facade remains a separate API.

    Ordinary prediction/correction does not revalidate unchanged model
    covariances or allocate a full Python diagnostics dictionary. Use
    :meth:`snapshot` only when those additional diagnostics are needed.

    This API does not infer elapsed time, associate detections, manage track
    IDs, or automatically tune measurement/process noise.
    """

    def __init__(self, *, x, P, F, Q, H, R):
        state = np.asarray(x, dtype=np.float64)
        if state.ndim == 1:
            n = state.shape[0]
        elif state.ndim == 2 and state.shape[1] == 1:
            n = state.shape[0]
        else:
            raise ValueError("x must have shape (N,) or (N, 1)")
        h = np.asarray(H, dtype=np.float64)
        if n < 1 or h.ndim != 2 or h.shape[0] < 1 or h.shape[1] != n:
            raise ValueError("H must have shape (M, N) with positive dimensions")
        self._dim_x, self._dim_z = n, h.shape[0]
        self._native = _core._StreamingFilter(
            _vector(state, n, "x"), _matrix(P, n, n, "P", scalar=True),
            _matrix(F, n, n, "F"), _matrix(Q, n, n, "Q", scalar=True),
            _matrix(h, self._dim_z, n, "H"),
            _matrix(R, self._dim_z, self._dim_z, "R", scalar=True),
        )

    @property
    def dim_x(self):
        return self._dim_x

    @property
    def dim_z(self):
        return self._dim_z

    @property
    def x(self):
        """Current state, copied from Rust as a flat array."""
        return self._native.x

    @property
    def P(self):
        """Current covariance, copied from Rust."""
        return self._native.p

    @property
    def F(self):
        return self._native.f

    @property
    def Q(self):
        return self._native.q

    @property
    def H(self):
        return self._native.h

    @property
    def R(self):
        return self._native.r

    def predict(self, *, u=None, B=None, alpha=1.0):
        """Predict with the stored model. Supply both control inputs or neither.

        Call ``set_process_model(F, Q)`` first when elapsed time changes the
        transition or process covariance. This method does not read a clock.
        """
        if (u is None) != (B is None):
            raise ValueError("u and B must be supplied together")
        b, control = None, None
        if B is not None:
            b = np.asarray(B, dtype=np.float64)
            if b.ndim != 2 or b.shape[0] != self.dim_x or b.shape[1] < 1:
                raise ValueError(f"B must have shape ({self.dim_x}, positive control dimension)")
            control = _vector(u, b.shape[1], "u")
            b = np.ascontiguousarray(b)
        self._native.predict(control, b, _alpha(alpha))

    def update(self, z, *, max_mahalanobis_squared=None):
        """Correct or skip, returning an explicit accepted/rejected/missing result.

        Gating is disabled by default. When enabled, reject if NIS exceeds
        the finite, nonnegative threshold. Rejection leaves every filter field
        unchanged, including diagnostics from the last accepted measurement.
        A preceding prediction remains committed. ``None`` skips correction
        and records the current state as the posterior. NaN is not a sentinel.
        """
        observation = None if z is None else _vector(z, self.dim_z, "z")
        threshold = (None if max_mahalanobis_squared is None
                     else float(max_mahalanobis_squared))
        return UpdateResult(*self._native.update(observation, threshold))

    def innovation(self, z):
        """Score a candidate measurement without changing state or diagnostics."""
        result = self._native.innovation(_vector(z, self.dim_z, "z"))
        return Innovation(**result)

    def update_into(self, z, x_out, P_out, *, max_mahalanobis_squared=None):
        """Correct and copy current state/covariance into caller-owned buffers.

        ``x_out`` and ``P_out`` must be writable, C-contiguous NumPy float64
        arrays with shapes ``(dim_x,)`` and ``(dim_x, dim_x)``. Disjoint rows
        of preallocated history arrays are supported. Outputs must not overlap
        each other or the supplied measurement, including strided views.

        This has the same correction, gating and missing-observation semantics
        as :meth:`update`; call :meth:`predict` separately. Every successful
        outcome writes the current state, including rejected and missing
        observations. Validation or numerical failure leaves both outputs and
        the entire filter unchanged. Outputs never expose native storage.
        """
        if z is None:
            observation = None
        else:
            supplied = np.asarray(z)
            # Contiguous float64 inputs retain their storage through _vector;
            # the native simultaneous borrow guards reject overlap. Check the
            # original storage here only when normalization can make a copy.
            may_copy = supplied.dtype != np.float64 or not supplied.flags.c_contiguous
            if may_copy and (np.shares_memory(supplied, x_out)
                             or np.shares_memory(supplied, P_out)):
                raise ValueError("measurement and output arrays must not overlap")
            observation = _vector(supplied, self.dim_z, "z")
        threshold = (None if max_mahalanobis_squared is None
                     else float(max_mahalanobis_squared))
        return UpdateResult(*self._native.update_into(
            observation, x_out, P_out, threshold,
        ))

    def copy_state_into(self, x_out, P_out):
        """Copy x/P into disjoint output buffers without changing the filter.

        The buffer requirements match :meth:`update_into`. Validation failure
        leaves both buffers untouched. Subsequent buffer edits cannot change
        this filter, and later filter operations cannot change the buffers.
        """
        self._native.copy_state_into(x_out, P_out)

    def set_process_model(self, F, Q):
        """Validate and replace F/Q together, retaining state and diagnostics."""
        n = self.dim_x
        self._native.set_process_model(
            _matrix(F, n, n, "F"), _matrix(Q, n, n, "Q", scalar=True),
        )

    def set_measurement_model(self, H, R):
        """Validate and replace H/R together; dimensions remain fixed."""
        n, m = self.dim_x, self.dim_z
        self._native.set_measurement_model(
            _matrix(H, m, n, "H"), _matrix(R, m, m, "R", scalar=True),
        )

    def reset(self, x, P):
        """Explicitly replace state/covariance, retaining models and clearing diagnostics."""
        n = self.dim_x
        self._native.reset(_vector(x, n, "x"), _matrix(P, n, n, "P", scalar=True))

    def snapshot(self):
        """Copy current/prior/posterior state and the last update diagnostics.

        After rejection these diagnostics still refer to the previous accepted
        update. Use ``UpdateResult`` or ``innovation(z)`` for the rejected input.
        """
        return self._native.snapshot()
