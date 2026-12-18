"""Output-only corrections. Observations come from the existing tracker."""

import numpy as np

from ..repairs.policy import Reports

PRIMARY = "continuity"
METHODS = ("merged", "ocsort", "adaptive", "geometry_only", "retention",
           "extent", "all_observed", PRIMARY)


def complete(boxes):
    """Estimate missing lower body and width using only the current frame.

    A short box high above the typical foot position may be an upper body.
    Small people farther from the camera are a known counterexample.
    """
    result = boxes.copy()
    if len(boxes) < 4:
        return result
    width, height = (boxes[:, 2:] - boxes[:, :2]).T
    scale = np.percentile(height, 75)
    gap = np.median(boxes[:, 3]) - boxes[:, 3]
    extra = np.clip(np.minimum(.8 * scale - height, gap), 0., .75 * height)
    extra[gap <= .25 * scale] = 0.
    result[:, 3] += extra
    # Allow up to 15 percent more width for narrow silhouettes. Preserve
    # horizontal center and taper to zero at width/height = 0.75.
    half = .075 * width * np.clip((.75 - width / (height + extra)) / .25, 0., 1.)
    result[:, 0] -= half
    result[:, 2] += half
    return result


class Continuity:
    """Wrap the frozen adaptive policy. One instance per stream, including empty frames."""

    def __init__(self, reference, fps):
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("Expected positive frames per second")
        self.reference = reference
        self.window = round(.4 * fps)
        self.remaining = {}

    def update(self, rows, risk, zoom, other, features):
        reports = self.reference.update(rows, risk, zoom, other, features)
        adaptive = reports["adaptive"]
        observed = adaptive.predictions  # empty for every observed-only policy
        if len(observed):
            raise ValueError("Unexpected forecasts in observed-only reference")
        keep = adaptive.keep.copy()
        active = {}
        for i, k in enumerate(rows[:, 1]):
            if adaptive.keep[i]:
                active[k] = self.window
            elif self.remaining.get(k, 0) > 0:
                keep[i] = True
                active[k] = self.remaining[k] - 1
        # Any missing ID loses its allowance. A restored observation cannot
        # renew the window or change the reference policy's future decisions.
        self.remaining = active
        boxes = complete(adaptive.boxes)
        return {
            "merged": reports["merged"],
            "adaptive": adaptive,
            "geometry_only": reports["geometry_only"],
            "retention": Reports(keep, adaptive.boxes, observed),
            "extent": Reports(adaptive.keep, boxes, observed),
            "all_observed": Reports(reports["merged"].keep, boxes, observed),
            PRIMARY: Reports(keep, boxes, observed),
        }
