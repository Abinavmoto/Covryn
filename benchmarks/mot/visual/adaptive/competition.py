"""Resolve overlapping observations with a crop that favors its own box."""

import numpy as np

from ...trials.risk import _iou, _peers


class Competition:
    """Output-only refinement for the current frame. Track IDs stay attached."""

    def __init__(self, width, height, fps):
        if not all(np.isfinite(v) and v > 0 for v in (width, height, fps)):
            raise ValueError("Expected positive dimensions and frame rate")

    def update(self, rows, risk, zoom, other, boxes):
        """Return one xyxy box per row. Abstain on ties and heavy overlap."""
        n = len(rows)
        if boxes.shape != (n, 4) or zoom.shape != (n, 5):
            raise ValueError("Expected one box and crop result per observation")
        result = boxes.copy()
        if n < 2:
            return result

        overlap = _peers(boxes)
        usable = (zoom[:, 0] > .10) & np.isfinite(zoom[:, 1:]).all(axis=1)
        usable &= (zoom[:, 3] > zoom[:, 1]) & (zoom[:, 4] > zoom[:, 2])
        selected = np.flatnonzero(usable & (overlap > 0.) & (overlap < .25))
        if not len(selected):
            return result

        # A crop centered on a neighbour is not evidence for the requesting ID.
        # Compare all proposals against the original, unshifted boxes at once.
        scores = _iou(zoom[selected, None, 1:], boxes[None, :, :])
        own = scores[np.arange(len(selected)), selected].copy()
        scores[np.arange(len(selected)), selected] = 0.
        idx = selected[own > scores.max(axis=1)]
        # Move halfway toward the winning crop, at most 1/16 of the width.
        limit = (boxes[idx, 2] - boxes[idx, 0]) / 16
        dx = (zoom[idx, 1] + zoom[idx, 3] - boxes[idx, 0] - boxes[idx, 2]) / 4
        shift = np.clip(dx, -limit, limit)
        result[idx, 0] += shift
        result[idx, 2] += shift
        return result
