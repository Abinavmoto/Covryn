"""Output-only experiments. One instance per stream, no labels or lookahead."""

from dataclasses import dataclass

import numpy as np

from ...trials.perspective import Perspective
from ...trials.risk import _peers
from ..confirm import Confirmation
from ..policy import Policies
from .forecast import Forecast


@dataclass
class Reports:
    # Observations align with the input rows. Forecasts are separate (ID, xyxy).
    keep: np.ndarray
    boxes: np.ndarray
    predictions: np.ndarray


METHODS = ("edge", "cautious", "observed", "locked_observed", "locked", "disputed_observed", "disputed")


def geometry(rows, risk, extent, visible):
    """Separate uncertain interior widths from sides cut by the image boundary."""
    box, raw = rows[:, 2:6], rows[:, 8:12]
    span = box[:, 2:] - box[:, :2]
    w, h = span.T
    scale = np.tile(span, (1, 2))
    margin = np.column_stack((raw[:, :2], extent - raw[:, 2:]))
    near = margin <= .05 * scale
    edge = near.any(axis=1)
    if visible is not None:
        # Dense profile uses visible extents. Never extend through the border.
        clipped = np.clip(box, 0., np.tile(extent, 2))
        invalid = (clipped[:, 2:] <= clipped[:, :2]).any(axis=1)
        clipped[invalid] = box[invalid]
        restored = visible.update(rows)
        return clipped, restored, restored, edge

    # Smallest correction: extend only a plausible, already truncated side.
    ratio = w / h
    outside = np.column_stack((box[:, :2], extent - box[:, 2:])) < 0
    plausible = np.tile(np.column_stack((ratio < .4, ratio > .33)), (1, 2))
    sign = np.array([-1., -1., 1., 1.])
    minimal = box + (outside & near & plausible) * scale * (.04 * sign)

    # Bound the missing width by the measured displacement and frame peers.
    dx = abs((raw[:, 0] - box[:, 0] + raw[:, 2] - box[:, 2]) / 2)

    def interior(peers):
        typical = np.median(ratio[peers]) if peers.sum() >= 3 else .40
        missing = np.clip((h * typical - w) / 2, 0., .15 * w)
        half = np.maximum(missing, np.minimum(dx, .10 * w))
        delta = np.where((risk >= .01) & ~edge, half, 0.)
        result = box.copy()
        result[:, 0] -= delta
        result[:, 2] += delta
        return result

    # Two independent extent hypotheses. One extends each affected side
    # by 15%, the other uses an aspect prior bounded to 10–40% of the span.
    moderate = interior((margin >= .03 * scale).all(axis=1)) + near * scale * (.15 * sign)
    shortfall = np.tile(np.column_stack((.4 * h - w, w / .4 - h)), (1, 2))
    full = interior(~edge) + near * np.clip(shortfall, .10 * scale, .40 * scale) * sign
    return minimal, moderate, full, edge


def evidence(rows, risk, zoom, other, scored):
    """Exploratory ranking score for either raw or repaired boxes."""
    if not len(rows):
        return np.empty(0)
    z, n = zoom[:, 0], other[:, 3]
    # Missing values abstain. The two models use different confidence scales.
    votes = (z < .10).astype(int) + (n < .10) - (z > .25) - (n > .50)
    p = np.clip(risk, 1e-4, 1 - 1e-4)
    height = rows[:, 5] - rows[:, 3]
    strength = np.log10(np.maximum(1 - rows[:, 7], .01)) if scored else 0.
    return (np.log(p / (1 - p)) - 3 * np.clip(np.log2(height / 90.), -.7, 2.)
            + 1.5 * strength + 1.1 * votes + 3 * _peers(rows[:, 2:6]))


class Repair:
    """Emit immediately. Geometric adjustments never feed back into Covryn."""

    def __init__(self, width, height, fps, *, scored):
        self.extent = np.array([width, height])
        self.scored = scored
        self.visible = None if scored else Perspective(width, height, fps, scored=False)
        self.policies = Policies()
        self.votes = Confirmation()
        self.previous = {}
        self.unanimous = set()
        self.admitted = set()
        self.locked = set()
        self.bridges = {
            k: Forecast(self.extent, fps, dense=not scored, compensate=k == "disputed")
            for k in ("locked", "disputed")
        }

    def update(self, rows, risk, zoom, other):
        """Call once per frame, including empty frames. Use PR #17 input shapes."""
        ids = rows[:, 1]
        if (rows.shape != (len(ids), 13) or risk.shape != ids.shape
                or zoom.shape != (len(ids), 5) or other.shape != (len(ids), 4)
                or len(set(ids)) != len(ids) or not np.all((risk >= 0) & (risk <= 1))):
            raise ValueError("Expected aligned observations with unique IDs and finite risks")
        decisions = self.policies.update(rows, risk, zoom, other)
        vote = self.votes.update(ids, decisions)
        small, moderate, boxes, edge = geometry(rows, risk, self.extent, self.visible)
        empty = np.empty((0, 5))
        result = {"edge": Reports(np.ones(len(rows), dtype=bool), small, empty)}

        def active(keys):
            return np.fromiter((k in keys for k in ids), bool, count=len(ids))

        # Double rejection requires all three checks in *each* frame.
        negative = ~decisions["consensus"][0]
        reject = negative & active(self.unanimous) & (risk >= .20) & (rows[:, 7] < .20) & self.scored
        self.unanimous = set(ids[negative])
        result["cautious"] = Reports(~reject, small, empty)
        keep = active(self.admitted) | vote["majority"] | (risk < .60)
        self.admitted = set(ids[keep])
        result["observed"] = Reports(keep, moderate, empty)

        corrected = rows.copy()
        corrected[:, 2:6] = boxes
        scores = np.column_stack([evidence(r, risk, zoom, other, self.scored)
                                  for r in (rows, corrected)])
        prior = np.array([self.previous.get(k, s) for k, s in zip(ids, scores, strict=True)])
        smoothed = .5 * (scores + prior.reshape(-1, 2))
        self.previous = dict(zip(ids, smoothed, strict=True))

        # Try another current-frame center only at admission. An alternate
        # person box in a crowd can pull an established ID off its target.
        protected = active(self.locked)
        centered = boxes.copy()
        use = (~protected & ~edge & (zoom[:, 0] > 0) & self.scored
               & np.isfinite(zoom[:, 1:]).all(axis=1))
        dx = (zoom[use, 1] + zoom[use, 3] - rows[use, 2] - rows[use, 4]) / 4
        centered[use, 0] += dx
        centered[use, 2] += dx
        # A repaired edge is admitted even when its crop lacks context.
        locked = protected | edge | (smoothed[:, 0] < 1.)
        self.locked = set(ids[locked])
        # Compare with reopening the decision after consecutive crop vetoes.
        disputed = vote["grace"] | (smoothed[:, 1] < -.5)
        for key, mask, adjusted in (("locked", locked, centered), ("disputed", disputed, boxes)):
            pred = self.bridges[key].update(rows, risk, mask)
            result[key + "_observed"] = Reports(mask, adjusted, empty)
            result[key] = Reports(mask, adjusted, pred)
        return result
