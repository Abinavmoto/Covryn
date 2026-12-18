"""Development-only diagnostics for frozen CLEAR rows. No tracker is rerun.

Credit a false positive if it could overlap any active pedestrian, even one
already claimed. This is an optimistic geometric ceiling, not an assignment.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from ..run import file_hash
from .streams import DEFAULT, DEV, archive, load, source


def history(ids, status):
    """Classify each FP by earlier/later hits of that ID in frame order."""
    hits = status == 1
    first = np.full(int(ids.max()) + 1, len(ids))
    last = np.full_like(first, -1)
    np.minimum.at(first, ids[hits], np.flatnonzero(hits))
    np.maximum.at(last, ids[hits], np.flatnonzero(hits))
    fp = np.flatnonzero(status == 0)
    prior = first[ids[fp]] < fp
    later = last[ids[fp]] > fp
    counts = np.bincount(prior + 2 * later, minlength=4)
    return dict(zip(("never_hit", "after_last", "before_first", "between_hits"), map(int, counts)))


def overlap(a, b, people):
    """Return feasibility at either endpoint and anywhere on the XYXY segment."""
    # Intersection cannot exceed the enclosing rectangle's overlap, and
    # log(area) is concave in blend weight, so area is smallest at an endpoint.
    lo, hi = np.minimum(a[:2], b[:2]), np.maximum(a[2:], b[2:])
    area = min(np.prod(a[2:] - a[:2]), np.prod(b[2:] - b[:2]))
    extent = np.minimum(hi, people[:, 2:]) - np.maximum(lo, people[:, :2])
    sizes = (people[:, 2:] - people[:, :2]).prod(1)
    possible = 3 * np.maximum(0, extent).prod(1) >= area + sizes - 1e-8
    delta = b - a
    moving = delta != 0
    inside = False
    for gt in people[possible]:
        # Split at every moving face crossing a parallel GT face. On each
        # interval 3*intersection - area(box) - area(gt) is quadratic.
        sides = np.stack((gt, gt[[2, 3, 0, 1]]))
        cuts = (sides[:, moving] - a[moving]) / delta[moving]
        ends = np.unique(np.r_[0, cuts[(cuts > 0) & (cuts < 1)], 1])
        weights = np.r_[ends, (ends[1:] + ends[:-1]) / 2]
        boxes = a + weights[:, None] * delta
        extent = np.minimum(boxes[:, 2:], gt[2:]) - np.maximum(boxes[:, :2], gt[:2])
        margin = (3 * np.maximum(0, extent).prod(1) - (boxes[:, 2:] - boxes[:, :2]).prod(1)
                  - np.prod(gt[2:] - gt[:2]))
        # Bias numerical ties toward admitting a possible match.
        if max(margin[0], margin[len(ends) - 1]) >= -1e-8:
            return True, True
        left, right, mid = margin[:len(ends)-1], margin[1:len(ends)], margin[len(ends):]
        # Fit A*t^2 + B*t + left on the local interval [0, 1].
        quadratic = 2 * (left + right - 2 * mid)
        linear = right - left - quadratic
        peak = (linear > 0) & (linear < -2 * quadratic)
        vertex = left[peak] - linear[peak] ** 2 / (4 * quadratic[peak])
        inside |= bool(np.any(margin >= -1e-8) or np.any(vertex >= -1e-8))
    return False, inside


def diagnose(data, cache, group, name):
    run = archive(group)
    ref = run["sequences"][name]
    path = cache / "original" / "data" / (name + ".txt")
    labels = source(data, group) / name / "gt/gt.txt"
    if (file_hash(path) != ref["output_sha256"]["original"]
            or file_hash(labels) != ref["labels_sha256"]):
        raise ValueError(f"Changed input on {name}")
    _, _, _, rows = load(cache, name)
    status = np.load(cache / (name + ".status.npy"))
    counts = run["scores"]["original"][name]
    # Read the rounded one-based MOT output itself, not pre-export coordinates.
    pred = np.loadtxt(path, delimiter=",", usecols=range(6), ndmin=2)
    if (not np.array_equal(pred[:, :2], rows[:, :2]) or status.shape != (len(rows),)
            or not np.isin(status, [-1, 0, 1]).all()
            or (status == 1).sum() != counts["TP"] or (status == 0).sum() != counts["FP"]):
        raise ValueError(f"Baseline rows or assignments changed on {name}")
    pred[:, 4:6] += pred[:, 2:4]
    gt = np.loadtxt(labels, delimiter=",", usecols=range(8), ndmin=2)
    gt = gt[(gt[:, 6] != 0) & (gt[:, 7] == 1)]
    gt = gt[np.argsort(gt[:, 0], kind="stable")]
    gt[:, 4:6] += gt[:, 2:4]
    endpoints = blends = 0
    for i in np.flatnonzero(status == 0):
        frame = pred[i, 0]
        start, stop = gt[:, 0].searchsorted([frame, frame + 1])
        edge, any_weight = overlap(pred[i, 2:6], rows[i, 8:12] + 1, gt[start:stop, 2:6])
        endpoints += edge
        blends += any_weight
    stats = dict(TP=counts["TP"], FP=counts["FP"], **history(pred[:, 1].astype(int), status),
                 endpoint_fp=endpoints, blend_fp=blends)
    return stats, rows[status == 1, 7].min(), rows[status == 0, 7]


def summarize(records):
    """Use one pooled threshold. A tie with the lowest TP must survive."""
    threshold = min(low for _, low, _ in records)
    totals = {k: sum(stats[k] for stats, _, _ in records) for k in records[0][0]}
    totals["min_tp_score"] = float(threshold)
    totals["removable_fp"] = sum(int((fp < threshold).sum()) for _, _, fp in records)
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--cache", type=Path, default=DEFAULT)
    parser.add_argument("--output", type=Path, default=DEFAULT / "oracle.json")
    args = parser.parse_args()
    result = {}
    for group in ("frcnn", "dense"):
        records = {n: diagnose(args.data, args.cache, group, n) for n in DEV
                   if n.startswith("MOT20") == (group == "dense")}
        result[group] = {n: summarize([r]) for n, r in records.items()}
        result[group]["COMBINED_SEQ"] = summarize(list(records.values()))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
