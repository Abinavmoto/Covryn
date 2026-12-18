"""Compare short-term motion forecasts without modifying association.

Inputs are confirmed observed rows. Call once per frame, including empty
frames. Each frame's forecast and its weights are fixed before that frame.
"""

import numpy as np


def _isolated(filtered, measured):
    """Keep predictions away from competing observations in either coordinate set."""
    lower = np.minimum(filtered[:, :2], measured[:, :2])
    upper = np.maximum(filtered[:, 2:], measured[:, 2:])
    overlap = ((lower[:, None, 0] < upper[:, 0]) & (lower[:, 0] < upper[:, None, 0])
               & (lower[:, None, 1] < upper[:, 1]) & (lower[:, 1] < upper[:, None, 1]))
    return overlap.sum(axis=1) == 1


def _forecast(predictions, errors):
    # Inverse recent absolute error, independently per axis. A one-percent
    # floor keeps repeated identical observations from locking a model in.
    weights = 1.0 / np.maximum(errors, 0.01)
    weights /= weights.sum(axis=1, keepdims=True)
    return (weights * predictions).sum(axis=1)


class Adaptive:
    """Per-ID competition among persistence, velocity and shared motion."""

    def __init__(self, width, height, fps, *, scored):
        self.scored = scored
        self.index = {}
        # A quarter second of memory. One sample at very low frame rates.
        self.alpha = 1.0 - 0.5 ** (1.0 / max(1.0, fps / 4.0))

    def update(self, rows):
        result = rows[:, 2:6].copy()
        n = len(rows)
        if not n:
            self.index = {}
            return result
        measured = rows[:, 8:12]
        centre = (measured[:, :2] + measured[:, 2:]) * 0.5
        size = result[:, 2:] - result[:, :2]
        prev = np.fromiter((self.index.get(k, -1) for k in rows[:, 1]), int, n)
        active = np.flatnonzero(prev >= 0)
        prior = prev[active]
        streak = _isolated(result, measured).astype(int)
        velocity = np.zeros_like(centre)
        errors = np.full((n, 3, 2), 0.05)
        if len(active):
            streak[active] *= np.minimum(3, self.streak[prior] + 1)
            velocity[active] = centre[active] - self.centre[prior]
            # Use the old loss vector, then score each individual expert.
            predictions = self.predictions[prior]
            past = self.errors[prior]
            forecast = _forecast(predictions, past)
            residual = abs(predictions - centre[active, None]) / size[active, None]
            errors[active] = past + self.alpha * (np.minimum(residual, 1.0) - past)

            # Once an ID has been isolated for three consecutive frames,
            # use the predicted location to assess the current measurement.
            origin = (result[active, :2] + result[active, 2:]) * 0.5
            motion = forecast - origin
            observation = centre[active] - origin
            extent = measured[active, 2:] - measured[active, :2]
            shape_ok = (np.maximum(size[active], extent)
                        <= 1.1 * np.minimum(size[active], extent)).all(axis=1)
            stable = streak[active] == 3
            reliable = shape_ok & ((rows[active, 7] >= 0.9) if self.scored else True)
            use = stable & reliable
            if self.scored:
                # Treat unusual forecast innovations as less informative.
                # A typical innovation moves the box by 1/4 of the residual.
                scale = np.maximum(0.01, np.median(past, axis=1)) * size[active]
                weight = 0.5 * scale / (scale + np.abs(forecast - centre[active]))
                step = weight * observation
                # Account for position uncertainty only when the measured
                # centre and shape cannot both be trusted. Keep this box
                # centred on the filtered estimate. Limit growth to 25%.
                weak = stable & ~reliable
                spread = np.minimum(np.abs(observation), abs(forecast - centre[active]))
                growth = 0.5 * np.minimum(spread, 0.25 * size[active])
                result[active[weak], :2] -= growth[weak]
                result[active[weak], 2:] += growth[weak]
            else:
                # Unranked detections require directional support. Move
                # halfway toward the nearer centre, at most 5% of the span.
                limit = np.minimum(np.abs(observation), 0.1 * size[active])
                step = np.where(motion * observation > 0,
                                0.5 * np.sign(motion) * np.minimum(abs(motion), limit), 0.0)
            result[active[use]] += np.tile(step[use], (1, 2))

        # Build all next-frame forecasts using measurements up to now.
        shared = np.median(velocity[active], axis=0) if len(active) >= 3 else 0.0
        self.predictions = np.stack((centre, centre + velocity, centre + shared), axis=1)
        self.index = {k: i for i, k in enumerate(rows[:, 1])}
        self.streak, self.centre, self.errors = streak, centre, errors
        return result
