"""Rust acceleration for a documented, experimental FilterPy linear subset.

The Python facade deliberately keeps mutable NumPy model attributes. For the
largest speed benefit, submit a complete sequence with ``batch_filter``. This
package does not replace all of FilterPy and is not published on PyPI yet.
"""
from .kalman import KalmanFilter, batch_filter, rts_smoother
from .common import Q_discrete_white_noise

__version__ = "0.1.0"
__all__ = ["KalmanFilter", "batch_filter", "rts_smoother", "Q_discrete_white_noise"]

