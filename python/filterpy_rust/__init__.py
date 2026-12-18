"""Covryn's compatible estimation, smoothing and object-tracking namespace.

The compatible ``KalmanFilter`` facade supports mutable NumPy attributes.
``StreamingKalmanFilter`` owns persistent native state with explicit model
setters; ``MultiObjectTracker`` associates externally supplied detections.
New code may import the same public objects from ``covryn``. See the API and
compatibility guides for supported contracts.
"""
from ._core import __version__
from .kalman import KalmanFilter, batch_filter, rts_smoother
from .common import Q_discrete_white_noise, Q_continuous_white_noise
from .streaming import StreamingKalmanFilter, Innovation, UpdateResult
from .tracking import (
    MultiObjectTracker, TrackedObject, TwoStageConfig, OverlapConfig, AssociationDiagnostics,
    DetectionAssociation,
)
from .sensor import ScalarSensorFilter, ReacquisitionPolicy, SensorEstimate, SensorHealth

__all__ = [
    "KalmanFilter", "StreamingKalmanFilter", "Innovation", "UpdateResult",
    "MultiObjectTracker", "TrackedObject", "TwoStageConfig", "OverlapConfig", "AssociationDiagnostics",
    "DetectionAssociation",
    "ScalarSensorFilter", "ReacquisitionPolicy", "SensorEstimate", "SensorHealth",
    "batch_filter", "rts_smoother", "Q_discrete_white_noise", "Q_continuous_white_noise",
]

