"""Bounded horizontal uncertainty margin for observed pedestrian boxes."""

import numpy as np


class Geometry:
    """Output-only adjustment. No forecasts, future frames or previous scores."""

    def __init__(self, width, height, fps):
        if not all(np.isfinite(v) and v > 0 for v in (width, height, fps)):
            raise ValueError("Expected positive image dimensions and frame rate")

    def update(self, rows, risk, zoom, other):
        """Use the filtered corners of all current confirmed observations."""
        boxes = rows[:, 2:6].copy()
        if not len(boxes):
            return boxes
        width, height = (boxes[:, 2:] - boxes[:, :2]).T
        # A fixed-aspect detector supplies no independent shape evidence.
        # Use a looser bound for small boxes only when current shapes vary.
        small = height <= 100.
        varied = np.ptp(width / height) >= .05
        aspect = np.where(small & varied, .50, .40)
        cap = np.where(small, .05, .025) * width
        pad = np.clip((aspect * height - width) / 2, 0., cap)
        boxes[:, 0] -= pad
        boxes[:, 2] += pad
        return boxes
