"""Restore a modest amount of missing body extent on an uninterrupted track."""

from statistics import median

import numpy as np

from benchmarks.mot.trials.risk import _peers


class Shape:
    """No track feedback. Weak observations cannot set a reference height."""

    def __init__(self, *, bold=False):
        self.bold = bold
        self.recent = {}

    def update(self, rows, det):
        boxes = rows[:, 2:6]
        result = boxes.copy()
        current = {}
        overlap = _peers(boxes) if len(rows) else []
        for i, row in enumerate(rows):
            key, confidence = row[1], row[7]
            span = row[4:6] - row[2:4]
            width, height = span
            past = self.recent.get(key, ())
            current[key] = (*past[-29:], (height, confidence))
            if width >= .50 * height or confidence >= .50 or overlap[i] >= .20:
                continue
            reliable = [h for h, q in past if q > .50]
            if len(reliable) < 5:
                continue
            ratio = median(reliable) / height
            if self.bold:
                if ratio <= 1.15:
                    continue
                pad = .075 * span
            else:
                # Require the associated detector to corroborate the shrinkage.
                if row[11] - row[9] >= height:
                    continue
                if not 1.25 < ratio < 1.4 or overlap[i] >= .10:
                    continue
                pad = .05 * span
            result[i, :2] -= pad
            result[i, 2:] += pad
        self.recent = current
        return result
