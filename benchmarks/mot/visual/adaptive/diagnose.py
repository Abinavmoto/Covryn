"""Post-hoc analysis of fixed emissions. Labels never enter the online policy."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from ...trials.paired import assignment
from ..compare import POOLED
from ..returning.diagnose import bins
from ..returning.score import dataset
from .features import CACHE, HELD, specs
from .policy import PRIMARY
from .score import verify


def histogram(raw, data, run):
    result = Counter()
    offset = person = 0
    for ids, overlap in zip(raw["tracker_ids"], data["similarity_scores"], strict=True):
        frame = run.status[offset:offset + len(ids)]
        missed = run.tracker[person:person + len(overlap)] < 0
        result.update(bins(overlap, frame[frame >= 0], missed))
        person += len(overlap)
        offset += len(ids)
    if (person != len(run.tracker) or offset != len(run.status)
            or result.total() != run.counts["FP"]):
        raise ValueError("FP accounting mismatch")
    return result


def changes(reference, candidate):
    count = Counter(reports=0, moved=0)
    for ids, after, box, new in zip(reference["tracker_ids"], candidate["tracker_ids"],
                                     reference["tracker_dets"], candidate["tracker_dets"], strict=True):
        if not np.array_equal(ids, after) or box.shape != new.shape:
            raise ValueError("Different frame or identity keys")
        count["reports"] += len(ids)
        count["moved"] += int(np.any(box != new, axis=1).sum())
    return count


def inspect(group, root, out):
    target = out / group
    verify(group, target, root)
    names = specs(group)
    methods = ("ocsort", "unchanged_box", PRIMARY)
    ds, benchmark = dataset(group, root, target, names, methods)
    rows, pooled = {}, {k: Counter() for k in (*methods, "coordinates")}
    for name in names:
        row = rows[name] = {}
        for key in methods:
            raw = ds.get_raw_seq_data(key, name)
            data = ds.get_preprocessed_seq_data(raw, "pedestrian")
            run = assignment(raw, data, benchmark, name, key)
            row[key] = histogram(raw, data, run)
            if key == "unchanged_box":
                before = raw
            elif key == PRIMARY:
                row["coordinates"] = changes(before, raw)
        for k, counter in row.items():
            pooled[k].update(counter)
    rows[POOLED] = pooled
    return dict(group=group, post_hoc=True, counts=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=HELD, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=CACHE)
    args = parser.parse_args()
    result = inspect(args.group, args.root, args.out)
    path = args.out / (args.group + "_diagnosis.json")
    path.write_bytes((json.dumps(result, indent=2) + "\n").encode("ascii"))
    print(args.group, result["counts"][POOLED])
