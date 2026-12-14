"""Supported noise-covariance helpers."""
from . import _core


def Q_discrete_white_noise(dim, dt=1.0, var=1.0, block_size=1, order_by_dim=True):
    """Discrete white-noise Q for dim 2, 3 or 4, with optional repeated blocks.

    Dimensions must be positive integers; dt and var must be finite and
    nonnegative. Ordering matches FilterPy for the supported dimensions.
    """
    if isinstance(dim, bool) or isinstance(block_size, bool):
        raise ValueError("dim and block_size must be positive integers")
    return _core.white_noise(dim, float(dt), float(var), block_size, order_by_dim)

