"""Retrospective scoring only. Never use the next frame in a repair decision."""

import numpy as np

from ...trials.paired import Trace, changes


def _positions(merged, majority):
    if not np.array_equal(merged.keys, majority.keys):
        raise ValueError("Majority trace must share identical evaluated person-frames")
    return {tuple(key): i for i, key in enumerate(merged.keys)}


def _holes(merged, run, positions):
    """Return the PR #17 isolated losses keyed by evaluated person-frame index."""
    lost = np.flatnonzero((merged.tracker >= 0) & (run.tracker < 0))
    holes = {}
    for i in lost:
        t, person = merged.keys[i]
        before = positions.get((t - 1, person))
        after = positions.get((t + 1, person))
        if (before is not None and after is not None
                and run.tracker[before] == merged.tracker[i] == run.tracker[after]):
            holes[i] = (before, after)
    return holes


def audit(merged: Trace, majority: Trace, candidate: Trace) -> dict[str, int]:
    """Score three frozen CLEAR traces sharing one camera and track ID generator.

    A repair must match the original person with the original ID at all three
    timestamps. An absent neighbour can hide a hole by lengthening the gap.
    New isolated losses can also arise by shortening a longer majority gap.
    The resulting integer counts can be added across independent sequences.
    """
    result = changes(merged, candidate, same_tracker=True)
    positions = _positions(merged, majority)
    cohort = _holes(merged, majority, positions)
    isolated = _holes(merged, candidate, positions)
    restored = broken = missing = wrong = masked = 0
    pred = candidate.tracker
    for i, (before, after) in cohort.items():
        if pred[i] < 0:
            missing += 1
            if pred[before] < 0 or pred[after] < 0:
                masked += 1
        elif pred[i] != merged.tracker[i]:
            wrong += 1
        elif pred[before] == pred[i] == pred[after]:
            restored += 1
        else:
            broken += 1
    new = isolated.keys() - cohort.keys()
    return dict(**result, cohort=len(cohort), restored_triplets=restored,
                broken_flanks=broken, missing_center=missing, wrong_center_id=wrong,
                masked_missing_neighbor=masked, isolated=len(isolated), new_isolated=len(new),
                new_isolated_from_matched=sum(1 for i in new if majority.tracker[i] >= 0))


def diagnose(merged, majority, rows, risk, zoom, other):
    """Describe the original holes with frozen evidence available at the center.

    The cohort is identified retrospectively using the next frame.
    A missing detector result is an abstention, never a positive vote.
    """
    from ..continuity import Continuity
    from ..zoom import Zoom

    positions = _positions(merged, majority)
    centers = _holes(merged, majority, positions)
    # CLEAR keys use person IDs, feature rows use raw tracker IDs.
    index = {tuple(key): i for i, key in enumerate(rows[:, :2])}
    selected = [index[merged.keys[i, 0], merged.tracker[i]] for i in centers]
    appearance, _, hog, nano = other[selected].T
    yolo = zoom[selected, 0]
    negatives = np.stack((hog < .5, nano < .1, yolo < Zoom.threshold)).sum(axis=0)
    split = negatives == 2
    support = (hog >= .5) | (nano >= .1) | (yolo >= Zoom.threshold)
    return dict(cohort=len(centers), unanimous=int(sum(negatives == 3)),
                hog_only=int(sum(split & (hog >= .5))), nano_only=int(sum(split & (nano >= .1))),
                zoom_only=int(sum(split & (yolo >= Zoom.threshold))),
                two_veto_one_abstention=int(sum(split & ~support)), no_veto=int(sum(negatives < 2)),
                age_at_least_ten=int(sum(rows[selected, 12] >= 10)),
                risk_below_tenth=int(sum(risk[selected] < .1)),
                appearance_support=int(sum(appearance >= Continuity.threshold)))
