"""After scoring, check the identities at both ends of extra or missed crossings."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from ...trials.paired import trace
from ..compare import POOLED
from ...trials.streams import frames
from ..history.replay import load
from ..movement.capacity import compare_reports
from .events import _crossings, _match
from .replay import OUT, specs
from .score import verify


def endpoints(path, width, fps, labels):
    """Replay the event rule to retain the two source observations per event."""
    rows = np.loadtxt(path, delimiter=",", ndmin=2)
    prior, result = {}, []
    for row in rows[np.argsort(rows[:, 0], kind="stable")]:
        if labels and row[6] == 0:
            continue
        t, key = row[:2]
        x = row[2] - 1 + .5 * row[4] - width / 2
        if abs(x) <= .01 * width:
            continue
        if key in prior:
            t0, x0 = prior[key]
            if x0 * x < 0 and t - t0 <= .5 * fps:
                result.append(((t0, key), (t, key)))
        prior[key] = t, x
    return result


def classify(events, pairs, taken, links):
    """Only audit events with no assigned partner."""
    if len(events) != len(pairs):
        raise ValueError("Unaligned events and source observations")
    counts = dict(same=0, different=0, one_missing=0, both_missing=0)
    for index, (first, last) in enumerate(pairs):
        if index in taken:
            continue
        a, b = links.get(first), links.get(last)
        if a is None and b is None:
            counts["both_missing"] += 1
        elif a is None or b is None:
            counts["one_missing"] += 1
        else:
            counts["same" if a == b else "different"] += 1
    return counts


def paired_indices(truth, reports):
    """Match under the frozen scoring rule and return paired event indices."""
    direction, dt, dy = np.abs(truth[:, None, :] - reports[None, :, :]).transpose(2, 0, 1)
    valid = (direction == 0) & (dt <= .25 + 1e-12) & (dy <= .05 + 1e-12)
    cost = np.where(valid, dt / .25 + dy / .05, 3 * (1 + min(valid.shape)))
    left, right = linear_sum_assignment(cost)
    keep = valid[left, right]
    return set(left[keep]), set(right[keep])


def diagnose(root, target, name, method, spec, expected):
    run = trace(root, target, name, method, "MOT17")
    gt_links, report_links = {}, {}
    for (t, person), identity in zip(run.keys, run.tracker, strict=True):
        if identity >= 0:
            gt_links[t, person] = identity
            report_links[t, identity] = person
    gt = root / name / "gt/gt.txt"
    out = target / method / "data" / (name + ".txt")
    width, height, fps = spec["width"], spec["height"], spec["fps"]
    truth = _crossings(gt, width, height, fps, labels=True)
    reports = _crossings(out, width, height, fps)
    left, right = paired_indices(truth, reports)
    if _match(truth, reports) != expected or len(left) != expected["matched"]:
        raise ValueError("Cannot reconcile event pairs")
    misses = classify(truth, endpoints(gt, width, fps, True), left, gt_links)
    extras = classify(reports, endpoints(out, width, fps, False), right, report_links)
    return dict(missed=misses, extra=extras), report_links


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/dance/val"))
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--cache", type=Path)
    args = parser.parse_args()
    target = args.out / "holdout"
    cache = args.cache or target
    names, lock = verify("holdout", target, args.root, cache)
    info = specs("holdout")
    scores = json.loads((args.out / "holdout.json").read_bytes())
    if scores["manifest_sha256"] != lock:
        raise ValueError("Scores do not match replay")
    audit, links = {}, {}
    for method in ("ocsort", "merged", "combined", "strict_width"):
        by_name, links[method] = {}, {}
        for n in names:
            by_name[n], links[method][n] = diagnose(
                args.root, target, n, method, info[n], scores["events"][method][n])
        sums = {k: Counter() for k in ("missed", "extra")}
        for result in by_name.values():
            for k in sums:
                sums[k].update(result[k])
        by_name[POOLED] = sums
        audit[method] = by_name
    counts = Counter()
    for n in names:
        data = load(cache, n)
        streams = [frames(data[k], info[n]["frames"]) for k in ("rows", "ocsort", "det")]
        for obs, oc, det in zip(*streams, strict=True):
            false = [(t, k) not in links["merged"][n] for t, k in obs[:, :2]]
            counts.update(compare_reports(obs, oc, det, false, links["ocsort"][n]))
    for kind in ("fp", "tp"):
        counts["source_" + kind] = sum(counts[f"{group}_{kind}"] for group in (
            "shared_source", "only_source_high", "only_source_low"))
        counts["oc_" + kind] = counts["shared_oc_" + kind] + counts["only_oc_" + kind]
        for key, method in (("source_", "merged"), ("oc_", "ocsort")):
            if counts[key + kind] != scores["scores"][method][POOLED][kind.upper()]:
                raise ValueError("Original row assignments differ")
    report = dict(post_hoc=True, manifest_sha256=lock, endpoints=audit, source_detector_rows=counts)
    print(json.dumps(report, indent=2))
