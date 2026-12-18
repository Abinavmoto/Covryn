"""Post-hoc analysis of frozen outputs. Never feed any of this into the tracker."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from ...trials.paired import assignment
from ..compare import POOLED
from .extract import CACHE
from .policy import PRIMARY
from .replay import GROUPS, specs
from .score import dataset, emissions, verify


def bins(overlaps, status, missed):
    """Maximum overlap with any evaluated GT. One label per CLEAR false positive."""
    if overlaps.shape != (len(missed), len(status)) or np.any(status < 0):
        raise ValueError("Expected retained predictions in evaluator order")
    fp = overlaps[:, status == 0]
    best = fp.max(axis=0, initial=0.)
    unclaimed = fp[missed].max(axis=0, initial=0.)
    near = (best >= .3) & (best < .5)
    return Counter(no_overlap=int((best == 0).sum()),
                   low=int(((best > 0) & (best < .3)).sum()),
                   near_missed=int((near & (unclaimed >= .3)).sum()),
                   near_matched_only=int((near & (unclaimed < .3)).sum()),
                   eligible=int((best >= .5).sum()))


def source_breakdown(base, actual, memory):
    """Classify submitted FP by the time since the last source observation."""
    count = Counter(forecast=0, first=0, returning=0, consecutive=0)
    last = {}
    for t, k in base:
        gap = t - last.get(k, t - memory - 1)
        if actual.get((t, k)) == 0:
            phase = "first" if gap > memory else "consecutive" if gap == 1 else "returning"
            count[phase] += 1
        last[k] = t
    count["forecast"] = sum(int(k not in base and v == 0) for k, v in actual.items())
    return count


def inspect(group, root, out):
    target = out / group
    record = verify(group, target, root)
    names = specs(group)
    methods = ("merged", "ocsort", PRIMARY)
    ds, benchmark = dataset(group, root, target, names, methods)
    result = {}
    for name, spec in names.items():
        stats = result[name] = {}
        for key in methods:
            raw = ds.get_raw_seq_data(key, name)
            data = ds.get_preprocessed_seq_data(raw, "pedestrian")
            run = assignment(raw, data, benchmark, name, key)
            offset = person = 0
            histogram = Counter()
            for ids, overlap in zip(raw["tracker_ids"], data["similarity_scores"], strict=True):
                frame = run.status[offset:offset + len(ids)]
                missed = run.tracker[person:person + len(overlap)] < 0
                histogram.update(bins(overlap, frame[frame >= 0], missed))
                person += len(overlap)
                offset += len(ids)
            if (person != len(run.tracker) or offset != len(run.status)
                    or histogram.total() != run.counts["FP"]):
                raise ValueError("Incorrect FP accounting")
            stats[key] = histogram
            if key == "merged":
                base = emissions(target, group, name, key, run)
            elif key == PRIMARY:
                actual = emissions(target, group, name, key, run)
                phase = source_breakdown(base, actual, max(1, round(2.5 * spec["fps"])))
                if phase.total() != histogram.total():
                    raise ValueError("Incorrect phase counts")
                stats["source"] = phase
    pooled = {k: Counter() for k in (*methods, "source")}
    for row in result.values():
        for k, counts in row.items():
            pooled[k].update(counts)
    result[POOLED] = pooled
    return dict(group=record["group"], post_hoc=True, false_positives=result)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=GROUPS, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=CACHE)
    args = parser.parse_args()
    result = inspect(args.group, args.root, args.out)
    path = args.out / (args.group + "_diagnosis.json")
    path.write_bytes((json.dumps(result, indent=2) + "\n").encode("ascii"))
    print(args.group, result["false_positives"][POOLED])
