"""Parallel causal output policies. Never feed a correction into either tracker."""

import numpy as np

from ...trials.risk import _peers
from ..repairs.policy import Reports
from ..returning.policy import Comparison as Prior
from .competition import Competition
from .geometry import Geometry
from .identity import Identity
from .learned import Learned

PRIMARY = "adaptive"
METHODS = ("merged", "combined", "geometry_only", "competition", "appearance",
           "unchanged_box", "learned", "unrestricted", "verified_return", PRIMARY)


def damp(boxes, proposed):
    """Reduce displacement and expansion as the nearest competing box approaches."""
    if not len(boxes):
        return boxes.copy()
    fraction = np.clip(1. - 2. * _peers(boxes), 0., 1.)
    return boxes + fraction[:, None] * (proposed - boxes)


class Comparison:
    """Use one instance per video. Each call contains exactly the current frame."""

    def __init__(self, width, height, fps, calibration, correction):
        args = width, height, fps
        self.prior = Prior(*args, calibration)
        self.geometry = Geometry(*args)
        self.learned = Learned(*args, correction)
        self.competition = Competition(*args)
        self.identity = Identity(*args)

    def update(self, rows, risk, zoom, other, features):
        evidence = rows, risk, zoom, other
        reference = self.prior.update(*evidence)
        raw = reference["merged"]
        previous = reference["combined"]
        votes = self.identity.update(*evidence, features)
        adaptive = self.geometry.update(*evidence)
        guarded = damp(raw.boxes, adaptive)
        fitted = self.learned.update(*evidence)
        alternate = self.competition.update(*evidence, previous.boxes)
        # An output-only veto on an observed return. No rewrite of earlier reports.
        appearance = previous.keep & votes
        # This mask requires a fresh streak after a miss. Strong crop agreement
        # can sustain a weak observation only on an uninterrupted track.
        keep = reference["without_rescue"].keep
        observed = raw.predictions  # always empty
        # Test immediate returns only when appearance gives positive evidence.
        immediate = self.prior.returning & previous.keep & self.identity.agreement
        return {
            "merged": raw,
            "combined": previous,
            "geometry_only": Reports(raw.keep, guarded, observed),
            "competition": Reports(previous.keep, alternate, previous.predictions),
            "appearance": Reports(appearance, previous.boxes, previous.predictions),
            "unchanged_box": Reports(keep, raw.boxes, observed),
            "learned": Reports(keep, fitted, observed),
            "unrestricted": Reports(keep, adaptive, observed),
            "verified_return": Reports(keep | immediate, guarded, observed),
            PRIMARY: Reports(keep, guarded, observed),
        }
