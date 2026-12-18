"""Causal interpretable risk that an emitted observation is a CLEAR false positive.

One state per stream. Inputs are confirmed, observed rows in source coordinates.
The training target excludes ignored detections. It cannot identify physical truth.
"""

from collections import deque

import numpy as np


NAMES = (
    "scored", "score_strength", "recent_strength", "first", "gap",
    "run_length", "previous_disagreement", "innovation", "recent_innovation",
    "size_innovation", "relative_height", "shape_deviation", "edge",
    "edge_shape_deviation", "neighbour_overlap",
)
CUTOFFS = (0.50, 0.75, 0.90)


def _iou(a, b):
    intersect = np.maximum(0., np.minimum(a[..., 2:], b[..., 2:]) -
                            np.maximum(a[..., :2], b[..., :2])).prod(axis=-1)
    area_a = (a[..., 2:] - a[..., :2]).prod(axis=-1)
    area_b = (b[..., 2:] - b[..., :2]).prod(axis=-1)
    return intersect / (area_a + area_b - intersect)


def _peers(boxes):
    # Maximum current overlap, excluding the observation itself.
    x, y, r, b = boxes.T
    area = (r - x) * (b - y)
    overlap = np.maximum(0., np.minimum(r[:, None], r) - np.maximum(x[:, None], x))
    overlap *= np.maximum(0., np.minimum(b[:, None], b) - np.maximum(y[:, None], y))
    np.fill_diagonal(overlap, 0.)
    return (overlap / (area[:, None] + area - overlap)).max(axis=1)


class Features:
    """Use only the current detector update and bounded, previously seen history."""

    def __init__(self, width, height, fps, *, scored):
        if not all(np.isfinite(v) and v > 0 for v in (width, height, fps)):
            raise ValueError("Invalid image dimensions or FPS")
        self.width = width
        self.height = height
        self.scored = scored
        self.horizon = max(1, round(2.5 * fps))
        self.last = {}
        self.expiry = deque()
        self.frame = 0

    def update(self, frame, ids, boxes, measured, scores):
        """Rows in and features out are in the same order. No labels are inputs."""
        if frame <= self.frame or frame != int(frame):
            raise ValueError("Use increasing integer frame numbers")
        ids = tuple(ids)
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate track ID")
        values = []
        for raw in (boxes, measured):
            a = np.asarray(raw, dtype=float)
            if (a.size != len(ids) * 4 or not np.isfinite(a).all()
                    or (a.reshape(-1, 4)[:, 2:] <= a.reshape(-1, 4)[:, :2]).any()):
                raise ValueError("Expected finite xyxy boxes with positive area")
            values.append(a.reshape(-1, 4))
        a, b = values
        s = np.asarray(scores, dtype=float)
        if s.shape != (len(ids),) or not ((s >= 0) & (s <= 1)).all():
            raise ValueError("Expected one confidence in [0, 1] per observation")
        self.frame = frame
        while self.expiry and frame - self.expiry[0][0] > self.horizon:
            old, keys = self.expiry.popleft()
            for key in keys:
                if key in self.last and self.last[key][0] == old:
                    del self.last[key]
        if not ids:
            return np.empty((0, len(NAMES)))
        self.expiry.append((frame, ids))
        # Retain the resolution of near-one scores without taking log(0).
        strength = -np.log10(np.maximum(1 - s, .001)) / 3 if self.scored else np.zeros(len(ids))
        innovation = 1 - _iou(a, b)
        prev = np.empty_like(a)
        first, gap, run, recent, uncertainty = np.zeros((5, len(ids)))
        for i, key in enumerate(ids):
            old = self.last.get(key)
            if old is None:
                first[i] = 1
                prev[i] = b[i]
                run[i] = 1
                recent[i] = strength[i]
                uncertainty[i] = innovation[i]
            else:
                t, prev[i], streak, recent[i], uncertainty[i] = old
                gap[i] = frame - t - 1
                run[i] = min(32, streak + 1) if t + 1 == frame else 1
            self.last[key] = (frame, a[i].copy(), run[i],
                              .75 * recent[i] + .25 * strength[i],
                              .75 * uncertainty[i] + .25 * innovation[i])
        span = a[:, 2:] - a[:, :2]
        measured_span = b[:, 2:] - b[:, :2]
        scale = np.minimum(1., np.abs(np.log2(measured_span / span)).max(axis=1))
        width, height = span.T
        relative = np.clip(np.log2(height / np.median(height)), -2., 2.) / 2
        aspect = width / height
        shape = np.minimum(1., np.abs(np.log2(aspect / np.median(aspect))) / 3)
        margins = np.minimum(b[:, :2], (self.width, self.height) - b[:, 2:])
        edge = (margins <= .05 * span).any(axis=1)
        return np.column_stack((
            np.full(len(ids), float(self.scored)), strength, recent, first,
            np.minimum(1., np.log2(1 + gap) / 5), np.log2(run) / 5,
            1 - _iou(prev, b), innovation, uncertainty, scale, relative, shape,
            edge, edge * shape, _peers(a),
        ))


def matrix(rows, width, height, fps, *, scored):
    """Replay confirmed rows. Columns are frame, id, xyxy, observed, score, measured xyxy."""
    state = Features(width, height, fps, scored=scored)
    obs = rows[rows[:, 6] == 1]
    if not len(obs):
        return np.empty((0, len(NAMES)))
    blocks = np.split(obs, np.flatnonzero(np.diff(obs[:, 0])) + 1)
    return np.vstack([state.update(r[0, 0], r[:, 1], r[:, 2:6], r[:, 8:12], r[:, 7])
                      for r in blocks])


def predict(x, model):
    """The saved linear coefficients already include logistic recalibration."""
    if tuple(model['features']) != NAMES:
        raise ValueError('Unexpected risk model features')
    z = model['intercept'] + x @ np.asarray(model['coefficients'])
    return 1. / (1. + np.exp(-np.clip(z, -40., 40.)))


class Risk:
    """One calibrated observation score per confirmed, observed input row."""

    def __init__(self, width, height, fps, *, scored, model):
        self.features = Features(width, height, fps, scored=scored)
        self.model = model

    def update(self, rows):
        """Call once per frame including empty frames. Never feeds back into tracking."""
        x = self.features.update(self.features.frame + 1, rows[:, 1], rows[:, 2:6],
                                 rows[:, 8:12], rows[:, 7])
        return predict(x, self.model)
