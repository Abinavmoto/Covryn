"""Post-score limits on deleting reports while keeping their boxes and IDs fixed."""

import numpy as np

from ..history.bounds import _frames, _max_matches


def limits(target, root, name, ref, oc_fp):
    """Compute necessary conditions under two different matching assumptions.

    'any' permits arbitrary one-to-one rematching at IoU 0.5 in each frame.
    'exact' requires every source person-frame to keep its original track ID.
    The latter makes every originally matched report mandatory. Only unused
    reports paired with unused labels can then increase the match count.
    """
    source = target / "merged/data" / (name + ".txt")
    streak = target / "streak/data" / (name + ".txt")
    gt = root / name / "gt/gt.txt"
    boxes = _frames(source, labels=False)
    core = _frames(streak, labels=False)
    truth = _frames(gt, labels=True)  # Reject distractors that could erase reports.
    lines = source.read_bytes().splitlines()
    kept = set(streak.read_bytes().splitlines())
    if not kept.issubset(lines) or oc_fp < 0 or int(oc_fp) != oc_fp:
        raise ValueError("Expected an unchanged streak subset and a nonnegative OC-SORT count")

    # Confirm that the trace, raw report order and ground-truth keys agree.
    ids = [(int(t), int(k)) for t, k, _ in (line.split(b",", 2) for line in lines)]
    mandatory = {(t, k) for (t, _), k in zip(ref.keys, ref.tracker, strict=True) if k >= 0}
    hit = np.array([key in mandatory for key in ids], dtype=bool)
    tp, fp = len(mandatory), len(lines) - len(mandatory)
    if (ids != sorted(ids, key=lambda key: key[0]) or int(hit.sum()) != tp
            or np.count_nonzero(ref.tracker >= 0) != tp
            or not np.array_equal(hit, ref.status) or (tp, fp) != (ref.counts["TP"], ref.counts["FP"])):
        raise ValueError("Inconsistent source trace")
    labelled = (np.loadtxt(gt, delimiter=",", ndmin=2, usecols=(0, 1, 6))
                if gt.stat().st_size else np.empty((0, 3)))
    assigned = dict(zip(map(tuple, ref.keys), ref.tracker, strict=True))
    keys = [(t, k) for t, k, marked in labelled if marked]
    if set(keys) != assigned.keys() or len(keys) != len(ref.keys):
        raise ValueError("Inconsistent ground truth")
    free = {}
    for t, k in keys:
        free.setdefault(t, []).append(assigned[t, k] < 0)

    maximum = streak_max = gain = streak_gain = offset = 0
    in_core = np.array([line in kept for line in lines], dtype=bool)
    for t, rows in boxes.items():
        sl = slice(offset, offset + len(rows))
        offset = sl.stop
        labels = truth.get(t, np.empty((0, 4)))
        maximum += _max_matches(rows, labels, 0)
        streak_max += _max_matches(core.get(t, ()), labels, 0)
        remaining = labels[free.get(t, [])]
        gain += _max_matches(rows[~hit[sl]], remaining, 0)
        streak_gain += _max_matches(rows[~hit[sl] & in_core[sl]], remaining, 0)
    if maximum < tp or offset != len(lines):
        raise ValueError("Source matches exceed available boxes or overlap")
    # One extra report can raise maximum cardinality by at most one.
    # At zero OC-SORT errors the strict target is impossible even with no reports.
    budget = int(oc_fp) - 1
    core_fp = int((in_core & ~hit).sum())
    return dict(source_tp=tp, source_fp=fp, oc_fp=int(oc_fp), strict_impossible=budget < 0,
                max_gain_any=maximum - tp, min_drop_any=max(0, len(lines) - maximum - budget),
                free_gain=gain, min_drop_exact=max(0, fp - gain - budget),
                withheld=len(lines) - len(kept), min_restore_any=max(0, tp - streak_max),
                restore_exact=int((hit & ~in_core).sum()), streak_source_fp=core_fp,
                min_drop_streak_exact=max(0, core_fp - streak_gain - budget))
