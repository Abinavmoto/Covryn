"""Exploratory truck admission for the construction footage only.

Inspired by https://docs.frigate.video/configuration/object_filters/#object-area
Bounds were selected after inspecting the original three labelled truck clips.
The rule decides whether to publish a current report. It never edits tracker state.
"""

import numpy as np


class AreaAdmission:
    """One instance per truck stream. Call once per frame, including empty ones."""

    def __init__(self, width, height):
        if not np.isfinite([width, height]).all() or min(width, height) <= 0:
            raise ValueError("Expected positive finite image dimensions")
        self.minimum = .075 * width * height
        self.maximum = .25 * width * height
        self.gaps = {}

    def update(self, rows):
        """Return admitted rows in source order, in xyxy + track ID format."""
        rows = np.asarray(rows)
        if (rows.ndim != 2 or rows.shape[1] != 5 or not np.isfinite(rows).all()
                or np.any(rows[:, 2:4] <= rows[:, :2]) or len(set(rows[:, 4])) != len(rows)):
            raise ValueError("Expected one finite xyxy box per track ID")
        # Preserve admission through four consecutive empty frames for this ID.
        current = {key: gap + 1 for key, gap in self.gaps.items() if gap < 4}
        keep = np.zeros(len(rows), dtype=bool)
        for i, (left, top, right, bottom, key) in enumerate(rows):
            area = (right - left) * (bottom - top)
            if key in self.gaps or self.minimum <= area <= self.maximum:
                keep[i] = True
                current[key] = 0
        self.gaps = current
        return rows[keep]
