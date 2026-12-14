"""Optional detector-independent bounding-box tracking with bounded state."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import islice
import operator

import numpy as np

from . import _core
from .kalman import _dim


def _sized_length(value):
    try:
        return len(value)
    except TypeError:
        return None


@dataclass(frozen=True)
class TrackedObject:
    """Snapshot of one active track, including predicted and tentative tracks.

    ``observed`` identifies a correction in this frame; ``confirmed`` means
    total observations have reached ``min_hits``. Neither flag establishes
    real-world identity. Confidence is the last detector score, not a variance.
    """

    id: int
    bbox: tuple[float, float, float, float]
    class_id: int | None
    confidence: float
    last_seen_s: float
    age_s: float
    hits: int
    confirmed: bool
    observed: bool
    velocity_x: float
    velocity_y: float


class MultiObjectTracker:
    """Associate unordered axis-aligned boxes and maintain local track IDs.

    Input boxes are ``[x_min, y_min, x_max, y_max]`` in one consistent coordinate
    system. Supply source timestamps in seconds, strictly increasing per stream.
    An empty frame predicts active tracks; tracks expire when time since their
    last observation exceeds ``max_age_s``. Output includes tentative and
    predicted tracks so the application can choose its display/event policy.

    Class-compatible, innovation-gated global assignment uses no appearance
    features. Crossings, prolonged occlusions and camera motion may change IDs.
    ``max_tracks`` and ``max_detections`` bound work and state; exceeding a limit
    raises ValueError without committing any part of that frame.

    The default noise values use pixel coordinates and are illustrative. Tune
    them for measured detector error, motion and scale. Detector scores never
    become measurement covariance automatically. One instance represents one
    independent stream; namespace IDs when combining streams or after reset.
    """

    def __init__(self, *, max_tracks=256, max_detections=256, max_age_s=1.0,
                 min_hits=2, max_mahalanobis_squared=16.0,
                 acceleration_spectral_density=25.0, size_spectral_density=4.0,
                 measurement_variance=4.0, initial_velocity_variance=100.0):
        if not hasattr(_core, "_MultiObjectTracker"):
            raise RuntimeError("This build lacks the Rust 'tracking' feature; standard Python wheels include it")
        validated_max_detections = _dim(max_detections, "max_detections")
        self._native = _core._MultiObjectTracker(
            max_tracks=_dim(max_tracks, "max_tracks"),
            max_detections=validated_max_detections,
            max_age_s=float(max_age_s), min_hits=_dim(min_hits, "min_hits"),
            max_mahalanobis_squared=float(max_mahalanobis_squared),
            acceleration_spectral_density=float(acceleration_spectral_density),
            size_spectral_density=float(size_spectral_density),
            measurement_variance=float(measurement_variance),
            initial_velocity_variance=float(initial_velocity_variance),
        )
        self._max_detections = validated_max_detections

    def _check_detection_count(self, count):
        if count is not None and count > self._max_detections:
            raise ValueError(
                f"detections capacity {self._max_detections} exceeded by requested count {count}"
            )

    def update(self, timestamp_s, boxes, *, scores=None, class_ids=None):
        """Process one frame atomically; return tracks ordered by local ID.

        All active tracks are returned, including unobserved predictions and
        tentative tracks. Explicitly inspect the ``observed`` and ``confirmed``
        fields when emitting downstream events.
        """
        # Reject ordinary oversized lists/arrays before conversion, copying, or
        # allocating default metadata. Array-like objects can report a different
        # shape during conversion, so their converted row count is checked too.
        self._check_detection_count(_sized_length(boxes))
        values = np.asarray(boxes, dtype=np.float64)
        if values.ndim == 1 and values.size == 0:
            values = values.reshape(0, 4)
        if values.ndim != 2 or values.shape[1] != 4:
            raise ValueError("boxes must have shape (N, 4) in xyxy order")
        n = len(values)
        self._check_detection_count(n)
        if scores is not None:
            count = _sized_length(scores)
            if count is not None and count != n:
                raise ValueError("scores must have shape (N,)")
        confidences = np.ones(n) if scores is None else np.asarray(scores, dtype=np.float64)
        if confidences.shape != (n,):
            raise ValueError("scores must have shape (N,)")
        if class_ids is None:
            ids = [None]*n
        else:
            count = _sized_length(class_ids)
            if count is not None and count != n:
                raise ValueError("class_ids must have length N")
            # Iterators remain supported without materializing an arbitrarily
            # long stream or trusting a custom sequence's claimed length.
            ids = list(islice(class_ids, n + 1))
        if len(ids) != n:
            raise ValueError("class_ids must have length N")
        normalized = []
        for value in ids:
            if value is None:
                normalized.append(None)
                continue
            try:
                ident = operator.index(value)
            except TypeError as exc:
                raise ValueError("class_ids must contain integers or None") from exc
            if isinstance(value, (bool, np.bool_)) or not 0 <= ident <= 2**32-1:
                raise ValueError("class_ids must be unsigned 32-bit integers or None")
            normalized.append(ident)
        rows = self._native.update(float(timestamp_s), np.ascontiguousarray(values),
                                   confidences.tolist(), normalized)
        return [TrackedObject(*row) for row in rows]

    def reset(self):
        """Clear all tracks and time; local IDs restart at 1 for the new stream."""
        self._native.reset()
