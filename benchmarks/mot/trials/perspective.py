"""Current-frame pedestrian projection. Nothing is fed back into assignment."""

import numpy as np


def _edge_gain(fps):
    """Approximate edge correlation for the dense constant-velocity profile.

    Divide all variances by measurement noise variance. Iterate the centre
    covariance to steady state and solve the scalar span random walk directly.
    The nominal gain approximates the posterior of a long, uninterrupted track.
    """
    dt = 1.0 / fps
    transition = np.array([[1.0, dt], [0.0, 1.0]])
    # Mirror for_dense_video and process_model in src/tracking.rs.
    noise = 1.5625 * np.array([[dt**3 / 3, dt**2 / 2], [dt**2 / 2, dt]])
    noise[0, 0] += dt
    cov = np.diag([1.0, 62.5])
    for _ in range(1024):
        prior = transition @ cov @ transition.T + noise
        updated = prior - np.outer(prior[:, 0], prior[0]) / (1.0 + prior[0, 0])
        if np.max(np.abs(updated - cov)) <= 1e-12:
            break
        cov = updated
    centre = updated[0, 0]
    span = 2.0 / (1.0 + np.sqrt(1.0 + 4.0 / (2.5 * dt)))
    # The two endpoints are centre +/- span/2 with independent state errors.
    return (centre - span / 4.0) / (centre + span / 4.0)


class Perspective:
    """Use the scored profile's full extent or the dense profile's visible extent.

    This convention is explicit. Confidence scores do not determine clipping.
    Each update receives confirmed observations of a single class.
    """

    def __init__(self, width, height, fps, *, scored):
        self.frame = np.array([width, height], dtype=float)
        if not np.isfinite([width, height, fps]).all() or min(width, height, fps) <= 0:
            raise ValueError("Expected positive, finite image dimensions and frame rate")
        self.full = scored
        self.gain = None if scored else _edge_gain(fps)

    def update(self, rows):
        """Return one xyxy box per input, preserving row order and tracker state."""
        filtered = rows[:, 2:6]
        raw = rows[:, 8:12]
        if not len(rows):
            return filtered.copy()
        contact = np.column_stack((raw[:, :2] == 0, raw[:, 2:] == self.frame))
        if self.full:
            inside = (raw[:, :2] >= 0).all(axis=1) & (raw[:, 2:] <= self.frame).all(axis=1)
            return self._complete(filtered, contact, inside)

        # An observed endpoint on the frame is pinned. An estimate outside
        # the image without a pinned measurement is projected back using
        # the expected covariance between endpoints on that axis.
        bounds = np.r_[0.0, 0.0, self.frame]
        limit = np.tile(self.frame, 2)
        clipped = np.clip(filtered, 0.0, limit)
        delta = np.where(contact, 0.0, clipped - filtered)
        free = clipped + self.gain * np.roll(delta, 2, axis=1)
        result = np.where(contact, bounds, np.clip(free, 0.0, limit))
        # A completely offscreen estimate has no visible span to project.
        invalid = ((clipped[:, 2:] <= clipped[:, :2]) |
                   (result[:, 2:] <= result[:, :2])).any(axis=1)
        result[invalid] = raw[invalid]
        return result

    @staticmethod
    def _complete(filtered, contact, inside):
        # A person's width and height scale together under weak perspective.
        # Infer one missing dimension from the median shape of intact peers.
        result = filtered.copy()
        peers = inside & ~contact.any(axis=1)
        one = inside & (contact.sum(axis=1) == 1)
        if peers.sum() < 3 or not one.any():
            return result
        width, height = (filtered[:, 2:] - filtered[:, :2]).T
        ratio = np.median(width[peers] / height[peers])
        shortfall = np.maximum(0.0, np.column_stack((height * ratio - width, width / ratio - height)))
        shifts = np.where(contact & one[:, None], np.tile(shortfall, (1, 2)), 0.0)
        result[:, :2] -= shifts[:, :2]
        result[:, 2:] += shifts[:, 2:]
        return result
