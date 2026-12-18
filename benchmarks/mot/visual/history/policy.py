"""Per-ID history for observed reports only. Never update the tracker with edits."""

import numpy as np

from ...trials.risk import _iou, _peers
from .control import CONTROLS

PRIMARY = "history"
VARIANTS = ("merged", "measured", "strong", "streak", "size", "motion",
            "duplicate", PRIMARY)
METHODS = (*CONTROLS, *VARIANTS)


class History:
    """One call per frame. Detections and track boxes are zero-based xyxy."""

    def __init__(self):
        self.recent = {}
        self.strong = {}
        self.heights = {}

    def update(self, rows):
        if rows.ndim != 2 or rows.shape[1] != 13:
            raise ValueError("Expected 13 columns per observed track")
        ids = rows[:, 1]
        boxes = rows[:, 2:6]
        if (len(set(ids)) != len(ids) or not np.isfinite(rows).all()
                or np.any(boxes[:, 2:] <= boxes[:, :2]) or np.any(rows[:, 6] != 1)):
            raise ValueError("Expected valid, unique, observed IDs")
        size_only = boxes.copy()
        moving = boxes.copy()
        all_rows = np.ones(len(rows), dtype=bool)
        keep = all_rows.copy()
        strong = rows[:, 7] > .50
        streak = np.zeros(len(rows), dtype=bool)
        recent, runs = {}, {}
        for i, row in enumerate(rows):
            key, score = row[1], row[7]
            lo, hi = row[2:4], row[4:6]
            span, center = hi - lo, (hi + lo) * .5
            if strong[i]:
                runs[key] = self.strong.get(key, 0) + 1
                streak[i] = runs[key] >= 3

            # For duplicate checks remember up to five observations, even over
            # gaps. The source never reuses IDs within a stream.
            past = self.heights.get(key, ())
            self.heights[key] = (*past[-4:], (span[1], score))
            if past:
                reference = [h for h, q in past if q > .50] or [h for h, _ in past]
                if span[1] >= 1.30 * np.median(reference):
                    stronger = boxes[rows[:, 7] > score]
                    keep[i] = not np.any(_iou(boxes[i], stronger) >= .50)

            # Motion needs eight *consecutive* preceding observations. Predict
            # one step using the displacement from t-5 to t-1.
            buf = self.recent.get(key, ())
            recent[key] = (*buf[-7:], (span, center))
            if len(buf) < 8 or score >= .25 or span[0] >= .55 * span[1]:
                continue
            typical = np.median([s for s, _ in buf], axis=0)
            if np.any(span < .70 * typical) or np.all(span >= .85 * typical):
                continue
            pad = .25 * np.maximum(0., typical - span)
            size_only[i, :2] -= pad
            size_only[i, 2:] += pad
            last = buf[-1][1]
            forecast = last + .25 * (last - buf[-5][1])
            if np.all(np.abs(center - forecast) <= .10 * typical):
                moving[i] = size_only[i]

        self.recent, self.strong = recent, runs
        if len(rows):
            # Evaluate all proposals before applying any, independent of row order.
            allowed = (_peers(boxes) < .20) & (_peers(moving) < .20)
            moving[~allowed] = boxes[~allowed]
        return {
            "merged": (all_rows, boxes),
            "measured": (all_rows, rows[:, 8:12]),
            "strong": (strong, boxes),
            "streak": (streak, boxes),
            "size": (all_rows, size_only),
            "motion": (all_rows, moving),
            "duplicate": (keep, boxes),
            PRIMARY: (keep, moving),
        }
