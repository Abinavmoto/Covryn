"""Post-score lower bounds on false positives from changing box edges alone.

Each source report stays in its original frame. Allow each edge to move
independently by a fraction of the original width or height. This diagnostic
uses labels and ignores identities. Never use it to generate tracker outputs.
"""

from collections import defaultdict

import numpy as np
from scipy.optimize import linear_sum_assignment


def _max_matches(boxes, truth, fraction):
    """Maximum one-to-one matches if the correct label for each box were known.

    Both arrays are xyxy, in the same coordinate system. For a given pair,
    moving an overhanging edge inward loses no intersection. Extending a short
    edge toward the label cannot lower IoU either. With the other axis fixed,
    IoU is nondecreasing in overlap / predicted length on this axis and in
    the overlap itself. Both quantities are nondecreasing during extension
    toward the label. Thus clamping the label edges to their allowed intervals
    gives a best attainable IoU for each pair. Different pairs may need
    different corrections, so at most one edge choice per box can count.
    """
    if not 0 <= fraction < .5:
        raise ValueError("Expected an edge fraction in [0, 0.5)")
    if not len(boxes) or not len(truth):
        return 0
    extent = np.tile(boxes[:, 2:] - boxes[:, :2], (1, 2)) * fraction
    lo, hi = boxes - extent, boxes + extent
    best = np.clip(truth, lo[:, None, :], hi[:, None, :])
    intersection = np.minimum(best[..., 2:], truth[:, 2:]) - np.maximum(best[..., :2], truth[:, :2])
    overlap = np.maximum(intersection, 0.).prod(axis=2)
    area = (best[..., 2:] - best[..., :2]).prod(axis=2) + (truth[:, 2:] - truth[:, :2]).prod(axis=1)
    # Give near-ties to the hypothetical corrector to keep the bound optimistic.
    possible = overlap / (area - overlap) >= .5 - 1e-9
    rows, cols = linear_sum_assignment(-possible.astype(int))
    return int(possible[rows, cols].sum())


def _frames(path, *, labels):
    if not path.stat().st_size:
        return {}
    data = np.loadtxt(path, delimiter=",", ndmin=2, comments=None)
    if (data.shape[1] < (8 if labels else 7) or not np.isfinite(data).all()
            or np.any(data[:, :2] != np.floor(data[:, :2]))
            or np.any(data[:, 0] < 1) or np.any(data[:, 1] < (0 if labels else 1))
            or np.any(data[:, 4:6] <= 0) or len(set(map(tuple, data[:, :2]))) != len(data)):
        raise ValueError(f"Expected finite positive boxes and unique frame/ID pairs in {path}")
    if labels:
        # The pinned TrackEval adapter drops zero-marked pedestrians. Other
        # classes can remove predictions as distractors, invalidating the bound.
        if np.any(data[:, 7] != 1) or not np.isin(data[:, 6], [0, 1]).all():
            raise ValueError("Bounds require DanceTrack person labels without distractors")
        data = data[data[:, 6] == 1]
    # Both files already use one-based MOT xywh. No pixel offset is needed.
    data[:, 4:6] += data[:, 2:4]
    if not np.isfinite(data).all() or np.any(data[:, 4:6] <= data[:, 2:4]):
        raise ValueError(f"Invalid corners in {path}")
    grouped = defaultdict(list)
    for row in data:
        grouped[int(row[0])].append(row[2:6])
    return {frame: np.asarray(rows) for frame, rows in grouped.items()}


def bounds(target, root, name):
    """Minimum possible FP counts on DanceTrack, with no additions or removals."""
    reports = _frames(target / "merged" / "data" / (name + ".txt"), labels=False)
    truth = _frames(root / name / "gt" / "gt.txt", labels=True)
    return {f"{pct}%": sum(len(boxes) - _max_matches(boxes, truth.get(t, ()), pct / 100)
                           for t, boxes in reports.items()) for pct in (0, 5, 10)}
