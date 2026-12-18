"""One update per frame, with no feedback to the source tracking state."""

import numpy as np

from .confidence import Confidence
from .recovery import Recovery
from .shape import Shape


PRIMARY = "combined"
METHODS = ("ocsort", "merged", "recovery", "shape", "confidence", PRIMARY,
           "bolder_shape", "width", "streak", "strict_width", "carry")


def adjusted_width(boxes):
    """Development-derived width correction. The centre stays fixed."""
    wh = boxes[:, 2:] - boxes[:, :2]
    index = np.searchsorted([.25, .32, .40, .50], wh[:, 0] / wh[:, 1])
    padding = np.take([.125, .05, .025, .025, 0.], index) * wh[:, 0]
    result = boxes.copy()
    result[:, 0] -= padding
    result[:, 2] += padding
    return result


def reports(boxes, ids):
    return np.column_stack((boxes, ids))


class Combined:
    """Primary alone, for measuring extra work after detection and tracking."""

    def __init__(self):
        self.recovery = Recovery()
        self.shape = Shape()
        self.confidence = Confidence()

    def parts(self, rows, det):
        extra = self.recovery.update(rows, det)
        corrected = self.shape.update(rows, det)
        mask = self.confidence.update(rows, det)
        return reports(extra[:, 2:6], extra[:, 1]), corrected, mask

    def update(self, rows, det):
        extra, corrected, mask = self.parts(rows, det)
        return np.vstack((reports(corrected[mask], rows[mask, 1]), extra))


class Decisions:
    """Controls for attribution. No history is shared between different videos."""

    def __init__(self):
        self.primary = Combined()
        self.bold = Shape(bold=True)
        self.strong = {}

    def update(self, rows, det):
        if (rows.shape != (len(rows), 13) or det.shape != (len(det), 6)
                or len(set(rows[:, 1])) != len(rows) or not np.isfinite(rows).all()
                or not np.isfinite(det).all() or np.any(rows[:, 4:6] <= rows[:, 2:4])
                or np.any(rows[:, 10:12] <= rows[:, 8:10]) or np.any(det[:, 3:5] <= det[:, 1:3])):
            raise ValueError("Expected valid observations and detection rows")
        extra, corrected, mask = self.primary.parts(rows, det)
        boxes, keys = rows[:, 2:6], rows[:, 1]
        original = reports(boxes, keys)
        wide = adjusted_width(boxes)
        previous = self.strong
        self.strong = {r[1]: previous.get(r[1], 0) + 1 for r in rows if r[7] > .50}
        streak = np.array([self.strong.get(k, 0) >= 3 for k in keys], dtype=bool)
        # An isolated lower score after five high scores can still be reported.
        # The streak resets either way. A missing observation never qualifies.
        carry = streak | np.array([previous.get(r[1], 0) >= 5 and r[7] >= .35
                                   for r in rows], dtype=bool)
        return {
            "merged": original,
            "recovery": np.vstack((original, extra)),
            "shape": reports(corrected, keys),
            "confidence": original[mask],
            PRIMARY: np.vstack((reports(corrected[mask], keys[mask]), extra)),
            "bolder_shape": reports(self.bold.update(rows, det), keys),
            "width": reports(wide, keys),
            "streak": original[streak],
            "strict_width": reports(wide[streak], keys[streak]),
            "carry": reports(wide[carry], keys[carry]),
        }
