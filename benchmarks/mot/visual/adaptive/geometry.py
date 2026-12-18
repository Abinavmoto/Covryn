"""Current estimates and two recent normalized residuals, one state per camera."""

import numpy as np


class Geometry:
    """Return xyxy corners for confirmed observations. Call once per frame."""

    def __init__(self, width, height, fps):
        if not all(np.isfinite(v) and v > 0 for v in (width, height, fps)):
            raise ValueError("Expected positive image dimensions and frame rate")
        self.previous = {}

    def update(self, rows, risk, zoom, other):
        box, raw = rows[:, 2:6], rows[:, 8:12]
        if not len(box):
            self.previous.clear()
            return box.copy()
        span = box[:, 2:] - box[:, :2]
        w, h = span.T
        valid = (zoom[:, 0] >= .10) & np.isfinite(zoom[:, 1:]).all(axis=1)
        crop = np.where(valid[:, None], zoom[:, 1:], box)
        center = (box[:, :2] + box[:, 2:]) / 2
        measured = (raw[:, :2] + raw[:, 2:]) / 2
        refined = (crop[:, :2] + crop[:, 2:]) / 2
        # Normalize by current box scale so the correction follows changes in size.
        offset = ((measured - center) + (refined - center)) / (4 * span)
        # Retain the filtered extent. A crop can expose part of a truncated body.
        shape = np.column_stack((np.clip(.45 * h / w - 1., 0., .125), np.zeros_like(w)))
        extra = np.maximum(shape, .5 * ((crop[:, 2:] - crop[:, :2]) / span - 1.))
        extra = np.minimum(extra, [.40, .20])
        value = np.column_stack((offset, extra))
        ids = rows[:, 1]
        recent = np.array([self.previous.get(k, (v, v)) for k, v in zip(ids, value, strict=True)])
        self.previous = {k: (v, prev[0]) for k, v, prev in zip(ids, value, recent, strict=True)}
        # A short consensus reduces jitter. Reuse only uninterrupted observations.
        shift = .75 * offset + .50 * recent[:, 0, :2]
        extra = np.maximum(extra, recent[:, :, 2:].mean(axis=1))
        center += span * np.clip(shift, [-.25, -.10], [.25, .10])
        radius = .5 * span * (1. + extra)
        return np.column_stack((center - radius, center + radius))
