"""Vary OC-SORT's confidence and confirmation rules on the same ordered detections."""

import numpy as np

from ...baselines import _load
from ...trials.streams import frames

# det_thresh, min_hits, use_byte. Lowering min_hits also shortens startup grace.
CONTROLS = {
    "ocsort": (.50, 3, False),
    "ocsort_byte": (.50, 3, True),
    "ocsort_one": (.50, 1, False),
    "ocsort_20": (.20, 3, False),
    "ocsort_30": (.30, 3, False),
}


def controls(det, spec):
    """Return one (frame, x1, y1, x2, y2, ID) matrix per pinned configuration."""
    count = spec["frames"]
    size = spec["height"], spec["width"]
    if count < 1 or min(size) <= 0 or det.ndim != 2 or det.shape[1] != 6:
        raise ValueError("Expected positive dimensions and (N, 6) detection rows")
    times = det[:, 0]
    if (not np.isfinite(det).all() or np.any(times < 1) or np.any(times > count)
            or np.any(times != np.floor(times)) or np.any(np.diff(times) < 0)):
        raise ValueError("Expected finite detections ordered by one-based frame")
    stream = frames(det, count)
    outputs = {}
    for key, (threshold, hits, byte) in CONTROLS.items():
        # A fresh module isolates the class-level track ID counter.
        tracker = _load("ocsort").OCSort(det_thresh=threshold, min_hits=hits, use_byte=byte)
        blocks = []
        for t, rows in enumerate(stream, 1):
            # Upstream scales coordinates in place. Give each run its own copy.
            current = np.array(rows[:, 1:], dtype=np.float64, copy=True)
            result = tracker.update(current, size, size)
            blocks.append(np.column_stack((np.full(len(result), t), result)))
        outputs[key] = np.concatenate(blocks)
    return outputs
