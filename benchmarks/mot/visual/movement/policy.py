"""Output decisions use only the reports available by the current frame."""

from statistics import median

import numpy as np

from ...trials.risk import _peers
from .flow import independent

PRIMARY = "combined"
METHODS = ("ocsort", "merged", "streak", "movement", "confirmation", "aggressive",
           "motion_pixels", "correction", "unprotected", "protected", PRIMARY, "with_pixels")


class Movement:
    """Keep source observations intact unless two peers explain the same motion."""

    def __init__(self):
        self.recent = {}

    def update(self, rows):
        # Eight consecutive frames including this one. A missed frame resets history.
        boxes = rows[:, 2:6]
        self.recent = {row[1]: (*self.recent.get(row[1], ())[-7:], box.copy())
                       for row, box in zip(rows, boxes, strict=True)}
        keep = np.ones(len(rows), dtype=bool)
        if len(rows) < 3:
            return keep
        eligible = np.array([len(self.recent[k]) == 8 for k in rows[:, 1]])
        center = .5 * (boxes[:, :2] + boxes[:, 2:])
        for i in np.flatnonzero(eligible):
            path = np.asarray(self.recent[rows[i, 1]])
            size = path[:, 2:] - path[:, :2]
            if np.mean(size[:, 0] / size[:, 1]) >= .30:
                continue
            dx, dy = (center - center[i]).T
            peers = eligible & (rows[:, 7] > rows[i, 7]) & (np.abs(dy) <= .25 * size[-1, 1])
            left = np.flatnonzero(peers & (dx < 0))
            right = np.flatnonzero(peers & (dx > 0))
            if not len(left) or not len(right):
                continue
            # Stable ID tie-break, independent of row order.
            first = min(left, key=lambda j: (-dx[j], rows[j, 1]))
            second = min(right, key=lambda j: (dx[j], rows[j, 1]))
            a = np.asarray(self.recent[rows[first, 1]])
            b = np.asarray(self.recent[rows[second, 1]])
            # Narrow horizontal gap between the stronger tracks throughout this window.
            if np.mean(np.maximum(0., b[:, 0] - a[:, 2]) / size[:, 0]) >= .20:
                continue
            # Keep any clear movement relative to the midpoint of the two peers.
            d = path - (a + b) * .5
            offset = .5 * (d[:, :2] + d[:, 2:])
            err = np.max(np.abs(offset - offset[-1]), axis=0) / size[-1]
            keep[i] = err[0] >= .15 or err[1] >= .025
        return keep


class Confirmation:
    """Keep observed reports unless shape and confidence stay suspect for eight frames."""

    def __init__(self, aggressive=False):
        self.recent = {}
        self.aggressive = aggressive

    def update(self, rows):
        keep = np.ones(len(rows), dtype=bool)
        active = {}
        for i, row in enumerate(rows):
            key = row[1]
            aspect = (row[4] - row[2]) / (row[5] - row[3])
            window = (*self.recent.get(key, ())[-7:], (aspect, row[7]))
            active[key] = window
            if len(window) < 8:
                continue
            ratio, score = zip(*window)
            if self.aggressive:
                keep[i] = median(ratio) >= .27 or max(score) >= .65
            else:
                keep[i] = median(ratio) >= .25 or max(score) >= .55
        self.recent = active
        return keep


class Guard:
    """Return a protection mask. Count only original tracker observations. IDs are never reused."""

    def __init__(self):
        self.independent = {}

    def update(self, rows):
        protected = np.zeros(len(rows), dtype=bool)
        boxes = rows[:, 2:6]
        for i, row in enumerate(rows):
            key = row[1]
            count = self.independent.get(key, 0)
            if count >= 20:
                protected[i] = True
                continue
            if row[7] <= .50:
                continue
            low = np.maximum(boxes[:, :2], boxes[i, :2])
            high = np.minimum(boxes[:, 2:], boxes[i, 2:])
            area = np.maximum(0., high - low).prod(axis=1)
            own = area[i]
            area[i] = 0
            if area.max() < .20 * own:
                self.independent[key] = count + 1
        return protected


class Braking:
    def __init__(self):
        self.previous = {}

    def update(self, rows):
        boxes, raw = rows[:, 2:6], rows[:, 8:12]
        center = (boxes[:, :2] + boxes[:, 2:]) * .5
        measured = (raw[:, :2] + raw[:, 2:]) * .5
        current = {key: (c, d) for key, c, d in zip(rows[:, 1], center, measured, strict=True)}
        previous, self.previous = self.previous, current
        result = boxes.copy()
        if not len(rows):
            return result
        possible = (rows[:, 7] > .50) & (_peers(boxes) < .20)
        for i in np.flatnonzero(possible):
            past = previous.get(rows[i, 1])
            if past is None:
                continue
            span = boxes[i, 2:] - boxes[i, :2]
            residual = (measured[i] - center[i]) / span
            axis = np.argmax(abs(residual))
            gap = residual[axis]
            if not .10 < abs(gap) <= .20:
                continue
            # Both centers moved in the same direction. The raw one trails.
            if (gap * (center[i, axis] - past[0][axis]) < 0
                    and gap * (measured[i, axis] - past[1][axis]) < 0):
                result[i, :2] = np.minimum(boxes[i, :2], raw[i, :2])
                result[i, 2:] = np.maximum(boxes[i, 2:], raw[i, 2:])
        return result


class Decisions:
    """Create a separate instance per video. Call on every frame, including empty frames."""

    def __init__(self):
        self.movement = Movement()
        self.confirmation = Confirmation()
        self.aggressive = Confirmation(aggressive=True)
        self.guard = Guard()
        self.correction = Braking()
        self.strong = {}

    def update(self, rows, flow):
        if (rows.shape != (len(rows), 13) or len(set(rows[:, 1])) != len(rows)
                or not np.isfinite(rows).all() or np.any(rows[:, 6] != 1)
                or np.any(rows[:, 4:6] <= rows[:, 2:4]) or np.any(rows[:, 10:12] <= rows[:, 8:10])
                or flow.shape != (len(rows), 6, 5, 3) or not np.isfinite(flow).all()):
            raise ValueError("Expected one valid observed box and flow grid per ID")
        boxes = rows[:, 2:6]
        all_rows = np.ones(len(rows), dtype=bool)
        self.strong = {r[1]: self.strong.get(r[1], 0) + 1 for r in rows if r[7] > .50}
        streak = np.array([self.strong.get(k, 0) >= 3 for k in rows[:, 1]], dtype=bool)
        moving = self.movement.update(rows)
        confirmed = self.confirmation.update(rows)
        aggressive = self.aggressive.update(rows)
        pixel = independent(rows, flow)
        trusted = self.guard.update(rows)
        revised = self.correction.update(rows)
        keep = trusted | (moving & confirmed)
        return {
            "merged": (all_rows, boxes),
            "streak": (streak, boxes),
            "movement": (moving, boxes),
            "confirmation": (confirmed, boxes),
            "aggressive": (aggressive, boxes),
            "motion_pixels": (pixel, boxes),
            "correction": (all_rows, revised),
            "unprotected": (moving & confirmed, boxes),
            "protected": (keep, boxes),
            PRIMARY: (keep, revised),
            "with_pixels": (trusted | (moving & confirmed & pixel), revised),
        }
