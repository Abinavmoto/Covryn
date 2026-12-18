"""Optimistic false-positive lower bounds for fixed rows. Evaluation only."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from .dense import check_inputs
from .online import GROUPS
from .run import file_hash


def eligible(boxes, labels, shift=0.):
    """Allow translation up to shift times width and height on each axis.

    Both arrays use MOT left, top, width, height. The maximum intersection
    along one axis occurs at the smallest reachable centre separation.
    """
    def span(axis):
        a, b = boxes[:, axis + 2, None], labels[:, axis + 2]
        delta = np.abs((boxes[:, axis, None] + a / 2) - (labels[:, axis] + b / 2))
        gap = np.maximum(0., delta - shift * a)
        return np.maximum(0., np.minimum(np.minimum(a, b), (a + b) / 2 - gap))

    intersection = span(0) * span(1)
    union = (boxes[:, 2] * boxes[:, 3])[:, None] + labels[:, 2] * labels[:, 3] - intersection
    # Slightly permissive on ties so rounding cannot raise the lower bound.
    return intersection >= (0.5 - 1e-9) * union


def unmatched(edges):
    # Maximum number of distinct prediction rows that can be credited.
    rows, cols = linear_sum_assignment(edges, maximize=True)
    return len(edges) - int(edges[rows, cols].sum())


def lower_bounds(original, measured, candidate, labels):
    available = eligible(original, labels) | eligible(measured, labels) | eligible(candidate, labels)
    movable = available | eligible(original, labels, .1)
    return unmatched(available), unmatched(movable)


def sequence(gt_path, paths, length, dense):
    gt = np.loadtxt(gt_path, delimiter=",", usecols=range(8), ndmin=2)
    # Give even ignored distractors one slot each. An ordinary scoring
    # pass can remove at most one prediction for each such label.
    ignored = [2, 7, 8, 12] + ([6] if dense else [])
    gt = gt[((gt[:, 7] == 1) & (gt[:, 6] != 0)) | np.isin(gt[:, 7], ignored)]
    gt = gt[np.argsort(gt[:, 0], kind="stable")]
    outputs = [np.loadtxt(path, delimiter=",", usecols=range(6), ndmin=2) for path in paths]
    for rows in [gt, *outputs]:
        frame = rows[:, 0]
        if (not np.isfinite(rows).all() or (rows[:, 4:6] <= 0).any()
                or (frame != np.floor(frame)).any() or (frame < 1).any()
                or (frame > length).any() or (np.diff(frame) < 0).any()):
            raise ValueError("Invalid coordinates or frame order")
    if any(not np.array_equal(a[:, :2], outputs[0][:, :2]) for a in outputs[1:]):
        raise ValueError("Predictions must have identical ordered frame and ID pairs")

    def split(rows):
        return np.split(rows[:, 2:6], np.searchsorted(rows[:, 0], np.arange(2, length + 1)))

    fixed = movable = 0
    for rows in zip(*(split(a) for a in outputs), split(gt)):
        a, b = lower_bounds(*rows)
        fixed += a
        movable += b
    return dict(three_boxes=fixed, also_translate_original_10pct=movable)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", required=True, choices=GROUPS)
    parser.add_argument("--data", type=Path, default=Path("data/MOT17/train"))
    parser.add_argument("--mot20", type=Path, default=Path("data/MOT20Labels/train"))
    parser.add_argument("--output", type=Path, default=Path("benchmark-output/online"))
    args = parser.parse_args()
    _, profile, names, _ = GROUPS[args.group]
    dense = args.group == "dense"
    root = args.mot20 if dense else args.data
    run = args.output / f"{args.group}_results.json"
    report = json.loads(run.read_bytes())
    check_inputs(root, report["sequences"], names)
    results = {}
    for name, info in report["sequences"].items():
        paths = []
        for key in (profile, "measured", "online"):
            path = args.output / key / "data" / f"{name}.txt"
            if file_hash(path) != info["output_sha256"][key]:
                raise ValueError(f"Unexpected {key} trajectory for {name}")
            paths.append(path)
        results[name] = sequence(root / name / "gt/gt.txt", paths, info["frames"], dense)
        if results[name]["three_boxes"] > report["scores"]["online"][name]["FP"]:
            raise ValueError(f"Lower bound exceeds measured FP on {name}")
    results["COMBINED_SEQ"] = {k: sum(r[k] for r in results.values()) for k in results[names[0]]}
    print(json.dumps(dict(group=args.group, run_sha256=file_hash(run), fp_lower_bounds=results), indent=2))


if __name__ == "__main__":
    main()
