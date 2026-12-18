"""Causal visual checks after missed observations or low detector confidence."""

import numpy as np


class Verification:
    """Use confirmed, observed detector rows only. Call once per frame."""

    def __init__(self, width, height, fps):
        self.history = {}

    def update(self, rows, risk, zoom, other):
        """Return a mask aligned to the current observations. Never backfill."""
        keep = np.zeros(len(rows), dtype=bool)
        current = {}
        for j, row in enumerate(rows):
            key, score = row[1], row[7]
            if score <= .50:
                continue
            count, prior = self.history.get(key, (0, False))
            count = min(3, count + 1)
            vote = zoom[j, 0] > .25 and other[j, 3] > .10
            corroborated = prior and vote
            current[key] = (count, vote)
            # Two consecutive crop agreements can confirm a high-quality
            # observation immediately. Otherwise require a third strong hit.
            ready = count >= 3 or (corroborated and score > .70)
            keep[j] = ready and (risk[j] <= .20 or corroborated)
        self.history = current
        return keep
