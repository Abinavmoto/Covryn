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


def Q_continuous_white_noise(dim, dt=1.0, spectral_density=1.0,
                             block_size=1, order_by_dim=True):
    """Discretize continuous white process noise for dim 2, 3, or 4.

    ``spectral_density`` is a continuous noise intensity, not the discrete
    helper's per-step ``var``. For a position/velocity model in metres and
    seconds, its units are m²/s³. Recompute Q when elapsed time changes.
    ``dt`` and density must be finite and nonnegative.
    """
    if isinstance(dim, bool) or isinstance(block_size, bool):
        raise ValueError("dim and block_size must be positive integers")
    return _core.continuous_white_noise(
        dim, float(dt), float(spectral_density), block_size, order_by_dim,
    )

