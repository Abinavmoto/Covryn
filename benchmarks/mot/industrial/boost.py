"""Online score reassessment inspired by Stanojević and Todorović, BoostTrack++.

See https://arxiv.org/abs/2408.13003, §§4.1–4.4. This adaptation uses
past observed boxes to estimate motion uncertainty. It is independent of
a detector, uses no future frames and does not implement the full tracker.
"""

import numpy as np


def _overlap(centres, sizes, position, extent):
    """Intersection over union of broadcast arrays of centre/size boxes."""
    common = np.minimum(np.minimum(sizes, extent),
                        .5 * (sizes + extent) - np.abs(centres - position))
    intersection = np.maximum(common, 0.).prod(axis=-1)
    return intersection / (sizes.prod(axis=-1) + extent.prod(axis=-1) - intersection)


def _similarity(boxes, paths, missed):
    """One row per detector box and one column per previous track."""
    sizes = (boxes[:, 2:] - boxes[:, :2])[:, None, :]
    centres = (.5 * (boxes[:, 2:] + boxes[:, :2]))[:, None, :]
    history = np.stack([[p[0]] * (7 - len(p)) + list(p) for p in paths])
    size = history[:, -1, 2:]
    # Average recent displacement, with no extrapolation of width or height.
    lengths = np.asarray([len(p) for p in paths])
    dt = np.clip(lengths - 1, 1, 3)[:, None]
    velocity = (history[:, -1, :2] - history[:, -4, :2]) / dt
    position = history[:, -1, :2] + (1. + missed[:, None]) * velocity
    ordinary = _overlap(centres, sizes, position, size)

    # Equation 7. Less reliable short or interrupted tracks have larger buffers.
    trust = .9 ** np.maximum(7 - lengths, missed)
    buffer = (1. - trust)[:, None]
    soft = _overlap(centres, sizes * (1. + buffer / 2.), position, size * (1. + buffer))
    shape = np.exp(-np.sum(np.abs(sizes - size) / np.maximum(sizes, size), axis=-1))

    # A diagonal sample covariance of recent increments, with relative noise
    # floors for centre, width and height. Covryn's posterior is not public.
    scale = np.tile(size, (1, 2))
    variances = np.var(np.diff(history, axis=1), axis=1)
    variances += (scale * [.12, .12, .16, .16]) ** 2
    variances *= 1. + missed[:, None]
    residual = np.concatenate((centres - position, sizes - size), axis=-1)
    d2 = np.sum(residual**2 / variances, axis=-1)
    likelihood = np.exp(-np.minimum(13.2767, d2))
    motion = np.where(d2 <= 13.2767, likelihood / likelihood.sum(axis=0), 0.)
    return (soft + shape + motion) / 3., ordinary, d2


class Boost:
    """Call before tracker.update. Use a new instance and previous=[] per video.

    Each track dictionary in previous is from the immediately preceding
    update. targets maps promoted detection indices to intended track IDs.
    Check actual associations after update, especially in the shared-motion
    preset where 0.50 is also the birth threshold.
    """

    def __init__(self, high=.50, *, gap_only=False):
        self.gap_only = gap_only
        self.high = high
        self.history = {}
        self.targets = {}

    def update(self, det, previous):
        det = np.asarray(det, dtype=float)
        if (det.ndim != 2 or det.shape[1] != 5 or not np.isfinite(det).all()
                or np.any(det[:, 2:4] <= det[:, :2])
                or np.any((det[:, 4] < 0.) | (det[:, 4] > 1.))):
            raise ValueError("Expected valid xyxy and score rows")
        self.targets = {}
        new = {}
        for track in previous:
            k = track["id"]
            path, age = self.history.get(k, ((), 0))
            if track["observed"]:
                box = np.asarray(track["box"], dtype=float)
                point = np.concatenate((.5 * (box[:2] + box[2:]), box[2:] - box[:2]))
                new[k] = ((*path[-6:], point) if not age else (point,), 0)
            elif path and age == 0:
                new[k] = (path, 1)
        self.history = new
        scores = det[:, 4].copy()
        weak = np.flatnonzero((scores >= .10) & (scores < self.high))
        if not len(weak) or not new or (self.gap_only and not any(age for _, age in new.values())):
            return scores

        keys = list(new)
        paths, missed = zip(*new.values(), strict=True)
        sim, overlap, d2 = _similarity(det[:, :4], paths, np.array(missed))
        strong = scores >= self.high
        blocked = (overlap[strong] >= .15).any(axis=0)
        confirmed = {row["id"] for row in previous if row["confirmed"]}
        for i in weak:
            j = int(sim[i].argmax())
            if self.gap_only and not missed[j]:
                continue
            score = sim[i, j]
            if (keys[j] not in confirmed or len(paths[j]) < 3 or blocked[j]
                    or overlap[i, j] < .30 or d2[i, j] > 13.2767):
                continue
            # Refuse weak promotions near competing tracks or detector boxes.
            if (score - np.delete(sim[i], j).max(initial=0.) < .10
                    or score - np.delete(sim[:, j], i).max(initial=0.) < .10
                    or np.delete(overlap[i], j).max(initial=0.) >= .15):
                continue
            candidate = .65 * scores[i] + .35 * score ** 1.5
            if candidate >= self.high or score > .95 - .0075 * missed[j]:
                # Changing the stage is sufficient. Never increase it further.
                scores[i] = self.high
                self.targets[int(i)] = int(keys[j])
        return scores
