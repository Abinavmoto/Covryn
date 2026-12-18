"""Optional detector-independent bounding-box tracking with bounded state."""
from __future__ import annotations

from dataclasses import dataclass
from itertools import islice
from numbers import Real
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
class TwoStageConfig:
    """Opt-in confidence association and bounded lost-track retention.

    Thresholds must satisfy ``0 <= low <= high <= new_track <= 1``.
    ``max_lost_age_s`` measures time since the last matched observation and
    must be finite and at least the tracker's ``max_age_s``. Lost tracks need
    a high-confidence detection satisfying class, motion and predicted-box
    IoU gates to reactivate. Values are validated when creating a tracker.
    """

    low_confidence_threshold: float = 0.1
    high_confidence_threshold: float = 0.6
    new_track_threshold: float = 0.7
    max_lost_age_s: float = 3.0
    min_reactivation_iou: float = 0.1


@dataclass(frozen=True)
class OverlapConfig:
    """Opt-in IoU assignment for a tracker with a TwoStageConfig.

    The class and motion gates still apply. In the high-confidence pass,
    weight_by_confidence multiplies IoU by the detection score. The low pass
    uses unweighted IoU. Thresholds are validated when creating the tracker.
    """

    high_min_iou: float = 0.2
    low_min_iou: float = 0.5
    weight_by_confidence: bool = True


@dataclass(frozen=True)
class AssociationDiagnostics:
    """Decisions from the last successful frame, as an immutable snapshot.

    High matches include reactivations. Lost IDs describe the retained pool
    after the frame; expired IDs identify tracks removed during that frame.
    Suppressed births count unmatched detections below the birth threshold,
    including ignored detections. A failed update preserves these values.
    """

    single_stage_matches: int = 0
    high_confidence_matches: int = 0
    low_confidence_matches: int = 0
    ignored_detections: int = 0
    suppressed_births: int = 0
    new_track_ids: tuple[int, ...] = ()
    reactivated_track_ids: tuple[int, ...] = ()
    lost_track_ids: tuple[int, ...] = ()
    expired_track_ids: tuple[int, ...] = ()


@dataclass(frozen=True)
class DetectionAssociation:
    """Exact input-row assignment from the last successful frame.

    ``detection_index`` addresses the original, unfiltered input to ``update``.
    ``stage`` is one of ``birth``, ``single_stage``, ``high_confidence``,
    ``low_confidence`` or ``reactivation``. Suppressed detections and unobserved
    predictions have no record. Track IDs are local to a stream/reset session.
    """

    detection_index: int
    track_id: int
    stage: str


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
    last observation exceeds ``max_age_s`` in the default single-stage mode.
    Output includes tentative and
    predicted tracks so the application can choose its display/event policy.

    Class-compatible, innovation-gated global assignment uses motion by default.
    Optional RGB cues can help distinguish objects in a crossing. Similar colors,
    prolonged occlusions and camera motion may still change IDs.
    ``max_tracks`` and ``max_detections`` bound work and state; exceeding a limit
    raises ValueError without committing any part of that frame.

    The default noise values use pixel coordinates and are illustrative. Tune
    them for measured detector error, motion and scale. Detector scores never
    become measurement covariance automatically. One instance represents one
    independent stream; namespace IDs when combining streams or after reset.

    Pass ``two_stage=TwoStageConfig(...)`` to prioritize high-confidence
    matches, use weaker detections to maintain confirmed active tracks, and
    retain confirmed lost tracks for bounded high-confidence reactivation.
    Active tracks get first choice of high-confidence detections. Retained
    lost tracks share the same capacity and are visible via ``lost_tracks()``.

    ``association_metric="gaussian_likelihood"`` optionally ranks gated pairs
    using NIS plus log(det(innovation covariance)), penalizing diffuse
    predictions. The default ``"mahalanobis"`` keeps NIS-only ranking. Both
    maximize valid match count first and use the same NIS gate and lifecycle.
    Neither metric establishes physical identity in an ambiguous scene.

    With two stages, pass ``overlap=OverlapConfig(...)`` to replace NIS ranking
    with IoU assignment. Leave ``association_metric`` at its default in this mode.
    """

    def __init__(self, *, max_tracks=256, max_detections=256, max_age_s=1.0,
                 min_hits=2, max_mahalanobis_squared=16.0,
                 acceleration_spectral_density=25.0, size_spectral_density=4.0,
                 measurement_variance=4.0, initial_velocity_variance=100.0,
                 two_stage=None, association_metric="mahalanobis", overlap=None):
        if not hasattr(_core, "_MultiObjectTracker"):
            raise RuntimeError("This build lacks the Rust 'tracking' feature; standard Python wheels include it")
        validated_max_detections = _dim(max_detections, "max_detections")
        if two_stage is not None and not isinstance(two_stage, TwoStageConfig):
            raise TypeError("two_stage must be a TwoStageConfig or None")
        if not isinstance(association_metric, str):
            raise TypeError("association_metric must be a string")
        overlap_options = None
        if overlap is not None:
            if not isinstance(overlap, OverlapConfig):
                raise TypeError("overlap must be an OverlapConfig or None")
            if two_stage is None:
                raise ValueError("overlap requires two_stage")
            if association_metric != "mahalanobis":
                raise ValueError("overlap requires association_metric='mahalanobis'")
            if not isinstance(overlap.weight_by_confidence, bool):
                raise TypeError("weight_by_confidence must be a bool")
            overlap_options = (
                float(overlap.high_min_iou),
                float(overlap.low_min_iou),
                overlap.weight_by_confidence,
            )
        association = None if two_stage is None else (
            float(two_stage.low_confidence_threshold),
            float(two_stage.high_confidence_threshold),
            float(two_stage.new_track_threshold),
            float(two_stage.max_lost_age_s),
            float(two_stage.min_reactivation_iou),
        )
        self._native = _core._MultiObjectTracker(
            max_tracks=_dim(max_tracks, "max_tracks"),
            max_detections=validated_max_detections,
            max_age_s=float(max_age_s), min_hits=_dim(min_hits, "min_hits"),
            max_mahalanobis_squared=float(max_mahalanobis_squared),
            acceleration_spectral_density=float(acceleration_spectral_density),
            size_spectral_density=float(size_spectral_density),
            measurement_variance=float(measurement_variance),
            initial_velocity_variance=float(initial_velocity_variance),
            two_stage=association,
            association_metric=association_metric,
            overlap=overlap_options,
        )
        self._max_detections = validated_max_detections

    @classmethod
    def for_video(cls, *, width, height, fps, unscored=False, observation_recovery=False,
                  dense=False, shared_motion=False):
        """Track source-pixel boxes at a regular processed frame rate.

        Use actual source timestamps when calling update(). The video preset
        assumes successive observations overlap the predicted box. FPS sets
        the active time window. Two observations are required for confirmation.
        By default only scores of at least 0.6 can start tracks.

        Set unscored=True only for preselected boxes or unusable scores.
        Every row, including a zero score, may then start a track. Scores are
        validated and retained as metadata but have no effect on matching.

        Set observation_recovery=True to also check the last observed box
        when a lost target could have stopped while hidden. Another object
        arriving at that location may inherit the lost ID.

        Set dense=True with unscored=True for crowded scenes. This uses
        smoother motion estimates and matches active and lost tracks
        together. It cannot be combined with observation_recovery.

        Set shared_motion=True for scored video to estimate a common frame
        displacement from the median of provisional matches. A score of 0.5
        can start a track. Velocities are relative to the estimated shift.
        A group moving together can bias this estimate. Use this option alone.
        """
        for name, enabled in (("unscored", unscored), ("observation_recovery", observation_recovery),
                              ("dense", dense), ("shared_motion", shared_motion)):
            if not isinstance(enabled, bool):
                raise TypeError(f"{name} must be a bool")
        if shared_motion and (unscored or dense or observation_recovery):
            raise ValueError("shared_motion requires scored video without dense or observation_recovery")
        if dense and (not unscored or observation_recovery):
            raise ValueError("dense requires unscored=True and observation_recovery=False")
        if isinstance(fps, bool) or not isinstance(fps, Real):
            raise ValueError("fps must be a finite positive number")
        w, h = _dim(width, "width"), _dim(height, "height")
        if max(w, h) > 2**32 - 1:
            raise ValueError("Video dimensions must fit unsigned 32-bit integers")
        instance = cls.__new__(cls)
        instance._native = _core._MultiObjectTracker.for_video(
            w, h, float(fps), unscored, observation_recovery, dense, shared_motion,
        )
        instance._max_detections = instance._native.max_detections
        return instance

    def _check_detection_count(self, count):
        if count is not None and count > self._max_detections:
            raise ValueError(
                f"detections capacity {self._max_detections} exceeded by requested count {count}"
            )

    def update(self, timestamp_s, boxes, *, scores=None, class_ids=None, appearance_rgb=None):
        """Process one frame atomically; return tracks ordered by local ID.

        All active tracks are returned, including unobserved predictions and
        tentative tracks. Explicitly inspect the ``observed`` and ``confirmed``
        fields when emitting downstream events.

        Optionally supply one RGB triple of integers in [0, 255] or None per
        box. Missing colors leave the running estimate unchanged. Two-stage
        low-confidence matches neither use nor update the estimate.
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
        colors = None
        if appearance_rgb is not None:
            count = _sized_length(appearance_rgb)
            if count is not None and count != n:
                raise ValueError("appearance_rgb must have length N")
            colors = list(islice(appearance_rgb, n + 1))
            if len(colors) != n:
                raise ValueError("appearance_rgb must have length N")
            for i, rgb in enumerate(colors):
                if rgb is None:
                    continue
                if not isinstance(rgb, (list, tuple, np.ndarray)) or _sized_length(rgb) != 3:
                    raise ValueError("appearance_rgb entries must be RGB triples or None")
                channels = list(islice(rgb, 4))
                if len(channels) != 3 or any(
                    isinstance(x, (bool, np.bool_)) or not isinstance(x, (int, np.integer))
                    or not 0 <= x <= 255 for x in channels
                ):
                    raise ValueError("appearance_rgb channels must be integers in [0, 255]")
                colors[i] = [int(x) for x in channels]
        rows = self._native.update(float(timestamp_s), np.ascontiguousarray(values),
                                   confidences.tolist(), normalized, colors)
        return [TrackedObject(*row) for row in rows]

    def reset(self):
        """Clear all tracks and time; local IDs restart at 1 for the new stream."""
        self._native.reset()

    def lost_tracks(self):
        """Return retained lost tracks at the last successful frame timestamp.

        This is a snapshot query: it does not read a clock, advance prediction,
        or expire tracks. The default single-stage tracker always returns [].
        """
        return [TrackedObject(*row) for row in self._native.lost_tracks()]

    def diagnostics(self):
        """Return immutable association decisions for the last successful frame."""
        values = self._native.diagnostics()
        for name in ("new_track_ids", "reactivated_track_ids", "lost_track_ids",
                     "expired_track_ids"):
            values[name] = tuple(values[name])
        return AssociationDiagnostics(**values)

    def associations(self):
        """Return immutable detection-to-track records, ordered by input row.

        Use these records to attach detector attributes to track IDs; filtered
        output boxes need not equal the original detection boxes. Queries do
        not advance time. A failed update preserves the preceding snapshot;
        a successful empty frame clears it. ``reset()`` clears it as well.
        """
        return tuple(DetectionAssociation(*row) for row in self._native.associations())
