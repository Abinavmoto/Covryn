"""Offline repeated crossing and recovery checks for one DanceTrack sequence."""

import numpy as np
from scipy.optimize import linear_sum_assignment


def _crossings(path, width, height, fps, *, labels=False):
    """Read MOT xywh. Emit (direction, estimated seconds, relative height)."""
    if not path.stat().st_size:
        return np.empty((0, 3))
    rows = np.loadtxt(path, delimiter=",", ndmin=2, comments=None)
    if (rows.shape[1] < (8 if labels else 7) or not np.isfinite(rows).all()
            or np.any(rows[:, :2] != np.floor(rows[:, :2])) or np.any(rows[:, 0] < 1)
            or np.any(rows[:, 1] < (0 if labels else 1)) or np.any(rows[:, 4:6] <= 0)
            or len(set(map(tuple, rows[:, :2]))) != len(rows)):
        raise ValueError(f"Expected valid MOT boxes with unique frame and ID pairs in {path}")
    if labels:
        if np.any(rows[:, 7] != 1) or not np.isin(rows[:, 6], [0, 1]).all():
            raise ValueError("Expected DanceTrack person annotations")
        rows = rows[rows[:, 6] == 1]
    # Remove the one-pixel MOT offset before testing the image midline.
    centres = rows[:, 2:4] - 1 + rows[:, 4:6] / 2
    mid = width / 2
    last, events = {}, []
    for i in np.argsort(rows[:, 0], kind="stable"):
        frame, identity = rows[i, :2]
        x, y = centres[i]
        if abs(x - mid) <= .01 * width:
            continue
        prior = last.get(identity)
        last[identity] = frame, x, y
        if prior is None:
            continue
        start, x0, y0 = prior
        if (x0 < mid) == (x < mid) or frame - start > .5 * fps:
            continue
        # Interpolation happens only when the far edge of the band is cleared.
        part = (mid - x0) / (x - x0)
        seconds = (start - 1 + part * (frame - start)) / fps
        events.append((1 if x > mid else -1, seconds, (y0 + part * (y - y0)) / height))
    return np.asarray(events, dtype=float).reshape(-1, 3)


def _match(truth, reports):
    """First maximize pair count, then minimize normalized time and height error."""
    direction, dt, dy = np.abs(truth[:, None, :] - reports[None, :, :]).transpose(2, 0, 1)
    valid = (direction == 0) & (dt <= .25 + 1e-12) & (dy <= .05 + 1e-12)
    # Each valid pair costs at most two. One invalid pair must cost more
    # than the distance of all possible valid pairs combined.
    cost = np.where(valid, dt / .25 + dy / .05, 3 * (1 + min(valid.shape)))
    left, right = linear_sum_assignment(cost)
    keep = valid[left, right]
    matched = int(keep.sum())
    extra = len(reports) - matched
    duplicates = int(valid.any(axis=0).sum()) - matched
    result = dict(reference=len(truth), reported=len(reports), matched=matched,
                  missed=len(truth) - matched, extra=extra, duplicate_candidates=duplicates,
                  unrelated_extra=extra - duplicates)
    for sign, key in ((1, "left_to_right"), (-1, "right_to_left")):
        result[key + "_reference"] = int((truth[:, 0] == sign).sum())
        result[key + "_reported"] = int((reports[:, 0] == sign).sum())
        result[key + "_matched"] = int((truth[left[keep], 0] == sign).sum())
    return result


def compare(root, target, name, method, width, height, fps):
    """Counts are additive across clips. Never compare track numbers across runs."""
    if not all(np.isfinite(v) and v > 0 for v in (width, height, fps)):
        raise ValueError("Expected positive dimensions and frame rate")
    truth = _crossings(root / name / "gt/gt.txt", width, height, fps, labels=True)
    reports = _crossings(target / method / "data" / (name + ".txt"), width, height, fps)
    return _match(truth, reports)


def interruptions(ref, fps):
    """Given a paired.Trace, follow each matched-to-missed transition for 0.5 s."""
    if not np.isfinite(fps) or fps <= 0:
        raise ValueError("Expected positive frame rate")
    window = int(.5 * fps)
    if window < 2:
        raise ValueError("Need at least two frames of follow-up")
    order = np.lexsort((ref.keys[:, 0], ref.keys[:, 1]))
    keys = ref.keys[order]
    ids = ref.tracker[order]
    # A break in annotation coverage ends the observation window.
    boundary = (np.diff(keys[:, 1]) != 0) | (np.diff(keys[:, 0]) != 1)
    eligible = same = changed = one = censored = 0
    for run in np.split(ids, np.flatnonzero(boundary) + 1):
        starts = np.flatnonzero((run[:-1] >= 0) & (run[1:] < 0))
        for start in starts:
            if start + window >= len(run):
                censored += 1
                continue
            eligible += 1
            after = run[start + 1:start + window + 1]
            found = np.flatnonzero(after >= 0)
            if len(found):
                one += int(found[0] == 1)
                if after[found[0]] == run[start]:
                    same += 1
                else:
                    changed += 1
    return dict(eligible=eligible, censored=censored, same_id=same, changed_id=changed,
                still_missing=eligible - same - changed, one_frame=one)
