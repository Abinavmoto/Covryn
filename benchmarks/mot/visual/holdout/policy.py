"""Causal report selection for scored 2D detections. One instance per camera."""

import numpy as np

from ...trials.risk import _peers
from ..repairs.forecast import Forecast
from ..repairs.policy import Repair, Reports

PRIMARY = "aligned"
METHODS = ("merged", "majority", "cautious", "disputed", "continuous", "crowd",
           "temporal", "aligned_observed", PRIMARY)


class Comparison:
    """Compare policies on one shared tracker without feeding corrections back."""

    def __init__(self, width, height, fps, *, scored=True):
        if not scored:
            raise ValueError("Only scored streams are in this trial")
        self.reference = Repair(width, height, fps, scored=True)
        self.continuous = set()
        self.crowd = set()
        self.admitted = set()
        self.disputed = set()
        self.emitted = set()
        self.offsets = {}
        self.forecasts = {
            k: Forecast(self.reference.extent, fps, dense=False, compensate=True,
                        hold_size=k == PRIMARY)
            for k in ("continuous", "crowd", "temporal", PRIMARY)
        }

    def update(self, rows, risk, zoom, other):
        """Run once per frame, including empty frames. No later corrections."""
        previous = self.reference.update(rows, risk, zoom, other)
        report = previous["disputed"]
        ids = rows[:, 1]

        def seen(keys):
            return np.fromiter((k in keys for k in ids), bool, len(ids))

        raw, base = rows[:, 8:12], rows[:, 2:6]
        span = base[:, 2:] - base[:, :2]
        edge = (np.minimum(raw[:, :2], self.reference.extent - raw[:, 2:]) <= .05 * span).any(axis=1)
        # PR18 just updated the two running evidence scores in this same frame.
        score, repaired = np.array([self.reference.previous[k] for k in ids]).reshape(-1, 2).T
        enter = report.keep & (score < 1.)
        continuing = seen(self.continuous)
        continuous = continuing | edge | enter
        self.continuous = set(ids[continuous])

        # Independent alternative. A crowded entrance needs additional support.
        peers = _peers(report.boxes) if len(ids) else np.empty(0)
        support = (zoom[:, 0] >= .25) & (other[:, 3] >= .10)
        known = seen(self.crowd)
        crowd = known | edge | (enter & ((peers < .25) | support | (repaired < -.5)))
        self.crowd = set(ids[crowd])

        # Retire on a detector confidence collapse with adverse visual evidence.
        # Repeated, high-risk vetoes only pause output. Neither changes tracker state.
        retire = ~report.keep & (score >= 0.) & (rows[:, 7] < .5)
        active = edge | enter | (seen(self.admitted) & ~retire)
        pause = ~report.keep & seen(self.disputed) & (score >= 1.5)
        self.admitted = set(ids[active])
        self.disputed = set(ids[~report.keep])
        keep = active & ~pause

        valid = (zoom[:, 0] > 0) & np.isfinite(zoom[:, 1:]).all(axis=1)
        dx = np.where(valid, (zoom[:, 1] + zoom[:, 3] - base[:, 0] - base[:, 2]) / 2, 0.)
        signal = np.where(zoom[:, 0] > .10, dx, 0.)
        prior = np.array([self.offsets.get(k, 0.) for k in ids])
        self.offsets = dict(zip(ids, signal, strict=True))
        # Established IDs move only if two consecutive crops and the current
        # measurement agree on direction. Take half the smaller displacement.
        raw_dx = raw[:, 0] + raw[:, 2] - base[:, 0] - base[:, 2]
        agree = (risk >= .20) & (prior * signal > 0.) & (raw_dx * signal > 0.)
        correction = np.sign(signal) * np.minimum(abs(signal), abs(prior))
        established = seen(self.emitted)
        self.emitted = set(ids[keep])

        def shifted(ongoing, move=0.):
            boxes = report.boxes.copy()
            shift = np.where(edge, 0., .5 * np.where(ongoing, move, dx))
            boxes[:, 0] += shift
            boxes[:, 2] += shift
            return boxes

        empty = np.empty((0, 5))
        aligned = shifted(established, np.where(agree, correction, 0.))
        results = {
            "merged": Reports(np.ones(len(ids), bool), base, empty),
            "majority": Reports(seen(self.reference.votes.previous), base, empty),
            "cautious": previous["cautious"],
            "disputed": report,
            "aligned_observed": Reports(keep, aligned, empty),
        }
        for key, mask, boxes in (
            ("continuous", continuous, shifted(continuing)),
            ("crowd", crowd, shifted(known)),
            ("temporal", keep, shifted(established)),
            (PRIMARY, keep, aligned),
        ):
            pred = self.forecasts[key].update(rows, risk, mask)
            results[key] = Reports(mask, boxes, pred)
        return results
