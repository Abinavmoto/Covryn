"""After scoring, bound the matches available from existing reports and unused detections."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from ...trials.paired import trace
from ...trials.streams import frames
from ..history.attribution import _origin
from ..history.bounds import _max_matches
from .replay import OUT, load, specs
from .score import verify


def overlaps(boxes, labels):
    low = np.maximum(boxes[:, None, :2], labels[:, :2])
    high = np.minimum(boxes[:, None, 2:], labels[:, 2:])
    intersection = np.maximum(high - low, 0).prod(axis=-1)
    a = np.prod(boxes[:, 2:] - boxes[:, :2], axis=1)
    b = np.prod(labels[:, 2:] - labels[:, :2], axis=1)
    return intersection / (a[:, None] + b - intersection)


def frame_limits(rows, detections, labels, available, false):
    """XYXY on zero-based pixel coordinates. 'available' marks unmatched labels."""
    used = _origin(rows[:, 8:12], detections)
    unused = np.ones(len(detections), dtype=bool)
    unused[used] = False
    remaining = labels[available]
    extra = detections[unused, 1:5]
    scores = detections[unused, 5]
    raw = rows[false, 8:12]
    below = ~(overlaps(raw, labels) >= .5).any(axis=1)
    narrow = 0
    if len(labels) and len(raw):
        iou = overlaps(rows[false, 2:6], labels)
        best = iou.argmax(axis=1)
        truth = labels[best]
        width = raw[:, 2] - raw[:, 0]
        narrow = int(np.sum(available[best] & (iou.max(axis=1) > 0)
                            & (width < .8 * (truth[:, 2] - truth[:, 0]))))
    return {
        "source_fp": int(false.sum()),
        "fp_detector_below_half": int(below.sum()),
        "fp_narrow_detector_near_unmatched_label": narrow,
        "extra_above_half": _max_matches(extra[scores > .50], remaining, 0.),
        "extra_above_quarter": _max_matches(extra[scores > .25], remaining, 0.),
        "appearances": len(labels),
        "reports": len(rows),
        "detections": len(detections),
        "unused": len(extra),
        "placement_ceiling": min(len(rows), len(labels)),
        "raw_ceiling": _max_matches(detections[:, 1:5], labels, 0.),
        "extra_unedited": _max_matches(extra, remaining, 0.),
        "extra_adjusted_5pct": _max_matches(extra, remaining, .05),
        "extra_adjusted_10pct": _max_matches(extra, remaining, .10),
    }


def compare_reports(obs, oc, det, false, oc_matched):
    """Stratify original CLEAR outcomes by input row without reassigning identities."""
    src_rows = _origin(obs[:, 8:12], det)
    oc_rows = _origin(oc[:, 1:5], det)
    shared = set(src_rows).intersection(oc_rows)
    counts = Counter()
    for i, miss in zip(src_rows, false, strict=True):
        group = "shared_source" if i in shared else (
            "only_source_high" if det[i, 5] > .50 else "only_source_low")
        counts[group + ("_fp" if miss else "_tp")] += 1
    for i, row in zip(oc_rows, oc, strict=True):
        if det[i, 5] <= .50:
            raise ValueError("Unexpected low score from OC-SORT")
        group = "shared_oc" if i in shared else "only_oc"
        counts[group + ("_tp" if (row[0], row[5]) in oc_matched else "_fp")] += 1
    return counts


def capacity(target, root, cache, name, count):
    source = trace(root, target, name, "merged", "MOT17")
    control = trace(root, target, name, "ocsort", "MOT17")
    oc_matched = {(t, k) for (t, _), k in zip(control.keys, control.tracker, strict=True) if k >= 0}
    data = load(cache, name)
    gt = np.loadtxt(root / name / "gt/gt.txt", delimiter=",", ndmin=2)
    gt = gt[(gt[:, 6] != 0) & (gt[:, 7] == 1)]
    gt = gt[np.argsort(gt[:, 0], kind="stable")]
    gt[:, 2:4] -= 1
    gt[:, 4:6] += gt[:, 2:4]
    identities = dict(zip(map(tuple, source.keys), source.tracker, strict=True))
    matched = {(t, k) for (t, _), k in identities.items() if k >= 0}
    tally = Counter()
    streams = [frames(a, count) for a in (data["rows"], data["det"], gt, data["ocsort"])]
    for obs, det, labels, oc in zip(*streams, strict=True):
        available = np.array([identities[t, k] < 0 for t, k in labels[:, :2]], dtype=bool)
        false = np.array([(t, k) not in matched for t, k in obs[:, :2]], dtype=bool)
        tally.update(frame_limits(obs, det, labels[:, 2:6], available, false))
        tally.update(compare_reports(obs, oc, det, false, oc_matched))
    for kind in ("fp", "tp"):
        src = sum(tally[f"{group}_{kind}"] for group in (
            "shared_source", "only_source_high", "only_source_low"))
        ref = tally[f"shared_oc_{kind}"] + tally[f"only_oc_{kind}"]
        if src != source.counts[kind.upper()] or ref != control.counts[kind.upper()]:
            raise ValueError("Detector row breakdown does not match official counts")
    tp = source.counts["TP"]
    if (tally["reports"] != tp + source.counts["FP"]
            or tally["source_fp"] != source.counts["FP"]
            or tally["appearances"] != tp + source.counts["FN"]
            or tally["reports"] + tally["unused"] != tally["detections"]):
        raise ValueError("Source and available counts do not reconcile")
    tally["source_matches"] = tp
    return tally


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--root", type=Path, default=Path("data/dance/val"))
    args = parser.parse_args()
    target = args.out / "holdout"
    cache = args.cache or target
    names, lock = verify("holdout", target, args.root, cache)
    info = specs("holdout")
    clips = {n: capacity(target, args.root, cache, n, info[n]["frames"]) for n in names}
    total = Counter()
    for clip in clips.values():
        total.update(clip)
    minimum = (total["appearances"] * 67 + 99) // 100
    report = dict(post_hoc=True, manifest_sha256=lock, sequences=clips, combined=total,
                  required_for_67=minimum, additional_needed=max(0, minimum - total["source_matches"]))
    path = args.out / "capacity.json"
    path.write_bytes((json.dumps(report, indent=2) + "\n").encode("ascii"))
