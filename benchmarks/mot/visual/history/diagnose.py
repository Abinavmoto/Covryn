"""Post-score checks for multiple reports near the same labelled person."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from ...trials.paired import trace
from ...trials.risk import _iou
from ...trials.streams import frames
from .replay import OUT, specs
from .score import verify


def diagnose(target, root, name, count):
    run = trace(root, target, name, "merged", "MOT17")
    reports = np.loadtxt(target / "merged/data" / (name + ".txt"), delimiter=",", ndmin=2)
    truth = np.loadtxt(root / name / "gt/gt.txt", delimiter=",", ndmin=2)
    truth = truth[(truth[:, 6] != 0) & (truth[:, 7] == 1)]
    truth = truth[np.argsort(truth[:, 0], kind="stable")]
    for group in (truth, reports):
        group[:, 4:6] += group[:, 2:4]
    if len(reports) != len(run.status) or np.any(run.status < 0):
        raise ValueError("Check report alignment or ignored rows")
    scored = np.column_stack((reports[:, :6], run.status))
    assigned = dict(zip(map(tuple, run.keys), run.tracker, strict=True))
    matched_ids = set(reports[run.status == 1, 1])
    tally = Counter()
    for t, (rows, labels) in enumerate(zip(frames(scored, count), frames(truth, count),
                                           strict=True), 1):
        tally["excess_reports"] += max(0, len(rows) - len(labels))
        if not len(rows):
            continue
        false = rows[:, 6] == 0
        tally["false_positives"] += int(false.sum())
        tally["fp_on_never_matched_id"] += sum(k not in matched_ids for k in rows[false, 1])
        if not len(labels):
            continue
        overlap = _iou(rows[:, None, 2:6], labels[:, 2:6])
        nearest = labels[overlap.argmax(axis=1)]
        claimed = np.array([assigned[t, k] >= 0 for k in nearest[:, 1]])
        tally["fp_closest_label_matched"] += int((false & claimed & (overlap.max(axis=1) > 0)).sum())
        ratio = (rows[:, 4:6] - rows[:, 2:4]) / (nearest[:, 4:6] - nearest[:, 2:4])
        narrow = (ratio[:, 0] < .8) & (ratio[:, 1] > .8) & (ratio[:, 1] < 1.2)
        tally["narrow_fp"] += int((false & narrow).sum())
        tally["narrow_tp"] += int((~false & narrow).sum())
    if tally["false_positives"] != run.counts["FP"]:
        raise ValueError("Inconsistent false positive count")
    return tally


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--root", type=Path, default=Path("data/dance/val"))
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    target = args.out / "holdout"
    names, lock = verify("holdout", target, args.root, args.cache or target)
    info = specs("holdout")
    clips = {n: diagnose(target, args.root, n, info[n]["frames"]) for n in names}
    results = dict(post_hoc=True, manifest_sha256=lock, sequences=clips,
                   combined=sum(clips.values(), Counter()))
    (args.out / "diagnosis.json").write_bytes((json.dumps(results, indent=2) + "\n").encode("ascii"))
