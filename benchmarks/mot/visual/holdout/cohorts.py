"""Retrospective CLEAR audit. No trajectory decisions may depend on this module."""

import numpy as np

from ...trials.paired import Trace, changes
from ..repairs.cohort import _holes, _positions


def _counts(centers, flanks, expected, actual):
    restored = missing = wrong = broken = masked = 0
    for i in centers:
        left, right = flanks[i]
        if actual[i] < 0:
            missing += 1
            if actual[left] < 0 or actual[right] < 0:
                masked += 1
        elif actual[i] != expected[i]:
            wrong += 1
        elif actual[left] == actual[i] == actual[right]:
            restored += 1
        else:
            broken += 1
    return dict(cohort=len(centers), restored=restored, missing_center=missing,
                wrong_center_id=wrong, broken_flanks=broken, masked_missing_neighbor=masked)


def audit(merged: Trace, majority: Trace, disputed: Trace, candidate: Trace) -> dict[str, int]:
    """Check both frozen gap cohorts against one output sharing Covryn's IDs.

    Give majority priority for overlapping centers. The disputed cohort
    contains only additional gaps. A missing center with a missing neighbor
    is still a failed repair even though it no longer looks isolated.
    Also check losses from the disputed trace as an independent reference.
    This catches disputed gains that the merged tracker never matched.
    Sum these integers over separate cameras only after this per-camera audit.
    """
    result = changes(merged, candidate, same_tracker=True)
    positions = _positions(merged, majority)
    if not np.array_equal(merged.keys, disputed.keys):
        raise ValueError("Disputed trace must share identical evaluated person-frames")
    first = _holes(merged, majority, positions)
    second = _holes(merged, disputed, positions)
    current = _holes(merged, candidate, positions)
    vs_disputed = _holes(disputed, candidate, positions)
    for label, group, centers in (
        ("majority", first, first.keys()),
        ("disputed", second, second.keys() - first.keys()),
    ):
        counts = _counts(centers, group, merged.tracker, candidate.tracker)
        result.update({label + "_" + k: v for k, v in counts.items()})
    known = first.keys() | second.keys()
    new = current.keys() - known
    return dict(**result, overlap=len(first.keys() & second.keys()), cohort=len(known),
                restored_triplets=result["majority_restored"] + result["disputed_restored"],
                masked_missing_neighbor=(result["majority_masked_missing_neighbor"]
                                         + result["disputed_masked_missing_neighbor"]),
                isolated=len(current), new_isolated=len(new),
                isolated_vs_disputed=len(vs_disputed),
                new_isolated_from_matched=sum(1 for i in new if disputed.tracker[i] >= 0))
