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


def people(run):
    """Map a matched output ID back to its annotated person on this frame."""
    return {(t, k): label for (t, label), k in zip(run.keys, run.tracker, strict=True) if k >= 0}


def identity(base, actual, before, after, memory):
    """Compare both sides of observed gaps. A forecast cannot establish identity."""
    stats = Counter(same=0, different=0, unknown=0, false=0, ignored=0,
                    withheld_same=0, withheld_different=0, withheld_unknown=0,
                    withheld_false=0, withheld_ignored=0)
    last = {}
    for t, k in base:
        prior = last.get(k)
        last[k] = t
        if prior is None or not 1 < t - prior <= memory:
            continue
        # Evaluate both endpoints inside the candidate for accepted rows.
        # Only the merged trajectory can describe a withheld return.
        emit = (t, k) in actual
        source, matches = (actual, after) if emit else (base, before)
        value = source[t, k]
        if value != 1:
            reason = "false" if value == 0 else "ignored"
        elif (prior, k) not in matches:
            reason = "unknown"
        else:
            reason = "same" if matches[prior, k] == matches[t, k] else "different"
        stats[reason if emit else "withheld_" + reason] += 1
    return stats


def inspect(group, root, out):
    target = out / group
    record = verify(group, target, root)
    names = specs(group)
    methods = ("merged", "ocsort", PRIMARY)
    ds, benchmark = dataset(group, root, target, names, methods)
    result, identities = {}, {}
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
                before = people(run)
                keys = run.keys
            elif key == PRIMARY:
                actual = emissions(target, group, name, key, run)
                if not np.array_equal(keys, run.keys):
                    raise ValueError("Annotation IDs differ")
                memory = max(1, round(2.5 * spec["fps"]))
                identities[name] = identity(base, actual, before, people(run), memory)
                phase = source_breakdown(base, actual, memory)
                if phase.total() != histogram.total():
                    raise ValueError("Incorrect phase counts")
                stats["source"] = phase
    pooled = {k: Counter() for k in (*methods, "source")}
    for row in result.values():
        for k, counts in row.items():
            pooled[k].update(counts)
    result[POOLED] = pooled
    identities[POOLED] = Counter()
    for name in names:
        identities[POOLED].update(identities[name])
    return dict(group=record["group"], post_hoc=True, false_positives=result,
                return_identity=identities)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=GROUPS, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=CACHE)
    args = parser.parse_args()
    result = inspect(args.group, args.root, args.out)
    path = args.out / (args.group + "_diagnosis.json")
    path.write_bytes((json.dumps(result, indent=2) + "\n").encode("ascii"))
    print(args.group, result["return_identity"][POOLED])
