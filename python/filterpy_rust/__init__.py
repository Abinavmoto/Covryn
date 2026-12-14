"""Linear Kalman filtering and RTS smoothing with a Rust numerical core.

The Python API accepts NumPy arrays and supports mutable model attributes.
``batch_filter`` processes fixed-model measurement sequences in Rust and
returns state and covariance histories. See the API and compatibility guides
for supported shapes and FilterPy 1.4.5 behavior.
"""
from .kalman import KalmanFilter, batch_filter, rts_smoother
from .common import Q_discrete_white_noise

__version__ = "0.1.0"
__all__ = ["KalmanFilter", "batch_filter", "rts_smoother", "Q_discrete_white_noise"]

