"""Read labels only after checking the stored manifest and every output digest."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from ...run import file_hash
from ...trials.paired import trace
from ...trials.risk import _iou
from ...trials.streams import frames
from ..adaptive.score import criteria
from ..compare import POOLED
from ..holdout.inputs import check, digest
from ..returning.score import audit, measure
from .attribution import compare
from .bounds import bounds
from .policy import PRIMARY, METHODS, VARIANTS
from .replay import HERE, OUT, PREFIX, load, specs


def verify(split, target, root, cache):
    path = target / "manifest.json"
    if split == "holdout":
        check(path, file_hash(HERE / "frozen.json"))
    manifest = json.loads(path.read_bytes())
    info = specs(split)
    records = manifest["sequences"]
    if (manifest["split"] != split or manifest["primary"] != PRIMARY
            or manifest["specs"] != sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()
            or set(records) != set(info)):
        raise ValueError("Different experiment")
    for name, record in records.items():
        if (record["frames"] != info[name]["frames"] or set(record["outputs"]) != set(METHODS)
                or (split == "holdout" and record["prefix_frames"] != PREFIX)):
            raise ValueError(f"Incomplete record for {name}")
        if digest(load(cache, name)) != record["inputs"]:
            raise ValueError(f"Different input arrays for {name}")
        for method, checksum in record["outputs"].items():
            check(target / method / "data" / (name + ".txt"), checksum)
    for name, row in info.items():
        check(root / name / "gt/gt.txt", row["labels_sha256"])
        check(root / name / "seqinfo.ini", row["metadata_sha256"])
    return list(info), file_hash(path)


def proximity(path, status, gt, count):
    """For each unmatched report, find its closest labelled box in that frame."""
    reports = np.loadtxt(path, delimiter=",", ndmin=2, usecols=(0, 1, 2, 3, 4, 5))
    reports[:, 4:6] += reports[:, 2:4]
    peaks = []
    for rows, labels in zip(frames(reports[status == 0], count), frames(gt, count), strict=True):
        if len(rows):
            if len(labels):
                peaks.extend(_iou(rows[:, None, 2:6], labels[:, 2:6]).max(axis=1))
            else:
                peaks.extend([0.] * len(rows))
    bins, _ = np.histogram(peaks, bins=[0., .10, .40, .50, np.inf])
    if bins.sum() != (status == 0).sum():
        raise ValueError("Unaccounted false positives")
    return dict(zip(("under_10", "10_to_40", "40_to_50", "at_least_50"), map(int, bins), strict=True))


def explain(target, root, cache, results, info):
    attribution, limits, overlap = {}, {}, {}
    for name, spec in info.items():
        runs = {k: results[k][1][name] for k in ("merged", PRIMARY)}
        runs["ocsort"] = trace(root, target, name, "ocsort", "MOT17")
        attribution[name] = compare(load(cache, name), spec, target, name, runs)
        limits[name] = bounds(target, root, name)
        gt = np.loadtxt(root / name / "gt/gt.txt", delimiter=",", ndmin=2)
        gt = gt[(gt[:, 6] != 0) & (gt[:, 7] == 1)]
        gt = gt[np.argsort(gt[:, 0])]
        gt[:, 4:6] += gt[:, 2:4]
        overlap[name] = {k: proximity(target / k / "data" / (name + ".txt"),
                                      run.status, gt, spec["frames"]) for k, run in runs.items()}
    return dict(attribution=attribution, fp_floor=limits, best_overlap=overlap)


def score(split, out, root, workers, cache=None):
    target = out / split
    cache = cache or target
    names, lock = verify(split, target, root, cache)
    job = partial(measure, root=root, target=target, names=names, group="dance_new")
    with ProcessPoolExecutor(workers) as pool:
        results = dict(zip(METHODS, pool.map(job, METHODS), strict=True))
    scores = {k: result[0] for k, result in results.items()}
    paired = {k: audit(results["merged"][1], results[k][1], names)
              for k in VARIANTS if k != "merged"}
    failures = criteria(scores, paired)
    details = explain(target, root, cache, results, specs(split))
    return dict(split=split, manifest_sha256=lock, primary=PRIMARY, lookahead=0,
                scores=scores, paired=paired, failures=failures, **details,
                passed=not any(failures[PRIMARY].values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("development", "holdout"), default="holdout")
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--root", type=Path, default=Path("data/dance/val"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--require-win", action="store_true")
    args = parser.parse_args()
    result = score(args.split, args.out, args.root, args.workers, args.cache)
    path = args.out / (args.split + ".json")
    path.write_bytes((json.dumps(result, indent=2, allow_nan=False) + "\n").encode("ascii"))
    for key, values in result["scores"].items():
        print(key, values[POOLED])
    if args.require_win and not result["passed"]:
        raise SystemExit(1)
