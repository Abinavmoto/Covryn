"""Recover one observed box at the start of a gap, without changing source state."""

import numpy as np


def _iou(a, b):
    low = np.maximum(a[:, None, :2], b[:, :2])
    high = np.minimum(a[:, None, 2:], b[:, 2:])
    intersection = np.maximum(high - low, 0.).prod(axis=2)
    area_a = np.prod(a[:, 2:] - a[:, :2], axis=1)
    area_b = np.prod(b[:, 2:] - b[:, :2], axis=1)
    return intersection / (area_a[:, None] + area_b - intersection)


class Recovery:
    """One call per frame, including empty frames. Only source reports enter history."""

    def __init__(self):
        self.recent = {}

    def update(self, rows, det):
        previous = self.recent
        self.recent = {r[1]: (*previous.get(r[1], ())[-4:], r.copy()) for r in rows}
        absent = [buf for key, buf in previous.items() if key not in self.recent]
        empty = np.empty((0, 13), dtype=float)
        if not absent or not len(det):
            return empty

        # Remove every input already linked to a confirmed observation.
        used = (np.abs(det[:, None, 1:5] - rows[None, :, 8:12]).max(axis=2) < 1e-5).any(axis=1)
        options = det[~used]
        if not len(options):
            return empty

        # Compare current candidates with the last report, its one-step
        # constant-velocity prediction, and the last measured box.
        last = np.array([buf[-1] for buf in absent])
        first = np.array([buf[0] for buf in absent])
        delta = last[:, 2:6] - first[:, 2:6]
        velocity = .5 * (delta[:, :2] + delta[:, 2:]) / np.maximum(1., last[:, 0:1] - first[:, 0:1])
        pred = last[:, 2:6] + np.tile(velocity, (1, 2))
        d = options[:, 1:5]
        score = (.4 * _iou(last[:, 2:6], d) + .4 * _iou(pred, d) + .2 * _iou(last[:, 8:12], d))
        output = []
        for i, buf in enumerate(absent):
            if len(buf) < 3 or np.mean([r[7] for r in buf]) < .30:
                continue
            j = score[i].argmax()
            value = score[i, j]
            if value <= .35 or options[j, 5] < .35:
                continue
            if np.any(np.delete(score[:, j], i) >= value):
                continue
            if value - np.delete(score[i], j).max(initial=0.) < .10:
                continue
            a = last[i, 2:6]
            b = d[j]
            if _iou(np.array([a, b]), rows[:, 2:6]).max(initial=0.) > .05:
                continue
            if np.max(np.abs(np.log((a[2:] - a[:2]) / (b[2:] - b[:2])))) > .20:
                continue
            output.append((options[j, 0], last[i, 1], *((a + b) * .5), 1.,
                           options[j, 5], *b, last[i, 12] + 1))
        return np.asarray(output, dtype=float).reshape(-1, 13)
