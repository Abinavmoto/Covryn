"""Online confidence history for one stream and class of confirmed observations."""

from statistics import median

import numpy as np


class Trust:
    """Return a keep mask. Each call advances exactly one frame, including empty frames.

    Rows contain track ID, xyxy, current detector score before any reassessment and
    age in frames. Start a new instance whenever the source tracker is reset.
    """

    def __init__(self, *, crowded_only=True):
        self.crowded_only = crowded_only
        self.history = {}

    def update(self, rows):
        if (rows.shape != (len(rows), 7) or not np.isfinite(rows).all()
                or len(set(rows[:, 0])) != len(rows)
                or np.any(rows[:, 3:5] <= rows[:, 1:3])
                or np.any((rows[:, 5] < 0.) | (rows[:, 5] > 1.))):
            raise ValueError("Expected one finite box and a raw score in [0,1] per ID")
        # A missing ID cannot emit anything. Keep a short memory for a returning ID.
        current = {key: (admitted, (*past[-9:], 0.), gap + 1)
                   for key, (admitted, past, gap) in self.history.items() if gap < 4}
        keep = np.zeros(len(rows), dtype=bool)
        for i, row in enumerate(rows):
            key, score = row[0], row[5]
            admitted, past, _ = self.history.get(key, (False, (), 0))
            scores = (*past[-9:], score)
            if not admitted:
                padded = scores + (0.,) * max(0, 3 - len(scores))
                admitted = (score >= .75 or median(padded) >= .50
                            or (self.crowded_only and score >= .50 and not _competing(rows, i)))
            keep[i] = admitted
            current[key] = admitted, scores, 0
        self.history = current
        return keep


def _competing(rows, i):
    """Only a stronger peer with at least half overlap can delay an ordinary birth."""
    box = rows[i, 1:5]
    other = rows[rows[:, 5] > rows[i, 5], 1:5]
    if not len(other):
        return False
    overlap = np.minimum(other[:, 2:], box[2:]) - np.maximum(other[:, :2], box[:2])
    shared = np.maximum(0., overlap).prod(axis=1)
    areas = np.prod(box[2:] - box[:2]) + (other[:, 2:] - other[:, :2]).prod(axis=1)
    return bool(np.any(shared >= .50 * (areas - shared)))
