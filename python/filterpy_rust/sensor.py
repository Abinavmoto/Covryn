"""Timestamped scalar sensor estimation with explicit health and reacquisition."""
from __future__ import annotations

from dataclasses import dataclass
import math
import operator
from typing import Literal

from . import _core


@dataclass(frozen=True)
class ReacquisitionPolicy:
    """Opt-in reinitialization after a consistent sequence of rejected readings.

    Every confirming event must be rejected on the same side of the prediction.
    Adjacent event gaps may not exceed ``max_gap_s``; the range of confirming
    measurements may not exceed ``max_measurement_span`` in the signal's units.
    Both the count and duration limits must be met. Missing or accepted readings
    clear confirmation. This rule cannot distinguish a persistent sensor bias
    from a genuine process change.
    """

    min_rejections: int
    min_duration_s: float
    max_gap_s: float
    max_measurement_span: float

    def __post_init__(self):
        if isinstance(self.min_rejections, bool):
            raise ValueError("min_rejections must be an integer of at least 2")
        try:
            count = operator.index(self.min_rejections)
        except TypeError as error:
            raise ValueError("min_rejections must be an integer of at least 2") from error
        if count < 2:
            raise ValueError("min_rejections must be an integer of at least 2")
        object.__setattr__(self, "min_rejections", count)
        for name in ("min_duration_s", "max_gap_s", "max_measurement_span"):
            value = float(getattr(self, name))
            if not math.isfinite(value) or value <= 0:
                raise ValueError(f"{name} must be finite and positive")
            object.__setattr__(self, name, value)


@dataclass(frozen=True)
class SensorHealth:
    """Observation freshness, independent of the numerical uncertainty model.

    ``estimate_age_s`` measures time since an observation initialized, corrected
    or reinitialized the estimate. ``accepted_update_age_s`` counts only accepted
    Kalman corrections, so reinitialization does not erase the earlier gate
    history. Unknown ages are ``None``. Missing input preserves rejection
    history but is not additional rejection evidence.
    """

    freshness: Literal["unobserved", "fresh", "stale"]
    observation_age_s: float | None
    accepted_update_age_s: float | None
    estimate_age_s: float | None
    rejections_since_acceptance: int
    recovery_count: int


@dataclass(frozen=True)
class SensorEstimate:
    """Owned outcome of one timestamped observation event.

    An automatic reinitialization retains ``update_status='rejected'`` and the
    rejected candidate's NIS. ``recovery_action`` records the separate action.
    Initialization/reinitialization uses the current measurement once with
    covariance R. It is not another Kalman correction.
    """

    timestamp_s: float
    measurement: float | None
    estimate: float | None
    variance: float | None
    update_status: Literal["initialized", "accepted", "rejected", "missing"]
    mahalanobis_squared: float | None
    recovery_action: Literal["none", "reinitialized"]
    recovery_reason: Literal["consistent_rejections"] | None
    recovery_rejections: int
    estimate_age_before_update_s: float | None
    health: SensorHealth


class ScalarSensorFilter:
    """Rust-owned random-walk estimator for one timestamped physical signal.

    The model is F=H=1, Q=process_variance_rate*dt and R=measurement_variance.
    Use consistent signal units and seconds. The first finite observation
    initializes the state once; missing prefixes have no estimate. Subsequent
    observations must have finite, strictly increasing timestamps. ``None`` is
    the only missing-observation sentinel.

    Gating and recovery are disabled by default. Recovery requires a gate and
    an explicit :class:`ReacquisitionPolicy`. A complete :meth:`observe` call
    is atomic on error, including prediction and all health metadata.
    """

    def __init__(self, *, process_variance_rate, measurement_variance,
                 stale_after_s, max_mahalanobis_squared=None, recovery=None):
        if recovery is not None and not isinstance(recovery, ReacquisitionPolicy):
            raise TypeError("recovery must be a ReacquisitionPolicy or None")
        policy = (None if recovery is None else (
            recovery.min_rejections, recovery.min_duration_s,
            recovery.max_gap_s, recovery.max_measurement_span,
        ))
        self._native = _core._ScalarSensorFilter(
            process_variance_rate=float(process_variance_rate),
            measurement_variance=float(measurement_variance),
            stale_after_s=float(stale_after_s),
            max_mahalanobis_squared=(None if max_mahalanobis_squared is None
                                     else float(max_mahalanobis_squared)),
            recovery=policy,
        )

    def observe(self, timestamp_s, measurement):
        """Predict and process one event, returning its value and audit evidence.

        No clock is read. Missing observations advance the model after it has
        initialized. Invalid input or numerical failure leaves both the native
        estimate and timestamp/confirmation history unchanged.
        """
        result = self._native.observe(
            float(timestamp_s), None if measurement is None else float(measurement),
        )
        result["health"] = SensorHealth(**result["health"])
        return SensorEstimate(**result)

    def health_at(self, timestamp_s):
        """Read health at or after the last event without advancing event time.

        A future query does not prevent later observations at earlier query
        times, provided those observations still follow the last actual event.
        Staleness starts when estimate age is greater than or equal to the
        configured threshold. This query does not predict state/covariance.
        """
        return SensorHealth(**self._native.health_at(float(timestamp_s)))
