"""Frame-local output experiments. No veto affects Covryn's internal state."""

import numpy as np

from .continuity import Continuity
from .ink import Ink
from .zoom import Zoom

METHODS = ("streak", "continuity", "ink", "hog", "nanodet", "zoom",
           "consensus", "probation", "guarded", "refine", "combined")


class Policies:
    """One instance per video. Missing evidence never counts as a negative."""

    def __init__(self):
        self.history = {}
        self.frame = 0

    def update(self, rows, risk, zoom, other):
        self.frame += 1
        if not np.all(rows[:, 0] == self.frame):
            raise ValueError("Supply exactly one frame per call, including empty frames")
        current = rows[:, 2:6]
        appearance, contrast, margin, nano = other.T
        weak = dict(continuity=appearance < Continuity.threshold, ink=contrast < Ink.threshold,
                    hog=margin < .5, nanodet=nano < .10, zoom=zoom[:, 0] < Zoom.threshold)
        negative = weak["hog"] & weak["nanodet"] & weak["zoom"]
        # Count consecutive emitted observations, including any hidden by this policy.
        ids = rows[:, 1].astype(int)
        recent = [self.history.get(k, (0, False)) for k in ids]
        run = np.array([n+1 for n, _ in recent], dtype=int)
        repeated = negative & np.array([bad for _, bad in recent], dtype=bool)
        self.history = {k: (n, bad) for k, n, bad in zip(ids, run, negative, strict=True)}
        early = (run < 3) & (self.frame > 3)
        # Preserve a returning or new report unless all three pedestrian checks disagree.
        probation = early & negative
        contradiction = weak["continuity"] | weak["ink"]
        guarded = negative & (risk >= .5) & (contradiction | (early & repeated))
        veto = dict(streak=early, **weak, consensus=negative, probation=probation, guarded=guarded)
        result = {name: (~reject, current) for name, reject in veto.items()}
        # Ask for agreement from two independent crop models before moving a box.
        strong = (zoom[:, 0] >= .5) & (nano >= .10)
        corrected = current.copy()
        corrected[strong] += .25 * (zoom[strong, 1:] - current[strong])
        result["refine"] = (np.ones(len(rows), dtype=bool), corrected)
        result["combined"] = (~guarded, corrected)
        return result
