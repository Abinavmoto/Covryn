"""Evaluate only frozen industrial outputs. No tuning or feedback to the tracker."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..run import file_hash
from ..trials.paired import changes
from ..trials.streams import frames
from ..visual.compare import POOLED
from ..visual.returning.score import measure
from .conveyor_gt import convert
from .replay import HERE, METHODS, OUT, PRIMARY, SOURCES, TRUCKS

BELT = {"bag": "4cb592776150c2b46a47cfc1186366fa84bbd946b35f82bb965e1432294aafbd",
        "man": "e873a6cb3eee5c2ae2969f2fc77912ff324c00bc037905a7d0dce2400cba038a"}


def verify(out):
    records = json.loads((HERE / "frozen.json").read_bytes())
    if (records != json.loads((out / "manifest.json").read_bytes())
            or set(records) != set(SOURCES)):
        raise ValueError("Expected frozen predictions")
    for name, record in records.items():
        if (record["source"] != list(SOURCES[name])
                or file_hash(out / (SOURCES[name][0] + ".npy")) != record["sha256"]
                or set(record["methods"]) != set(METHODS)):
            raise ValueError(f"Unexpected inputs for {name}")
        for key, info in record["methods"].items():
            if file_hash(out / key / "data" / (name + ".txt")) != info["sha256"]:
                raise ValueError(f"Changed predictions for {key} on {name}")
    return records


def labels(earth, annotation, root):
    specs = json.loads((HERE / "earth.json").read_bytes())["sequences"]
    for name, (_, _, width, height, fps, length) in SOURCES.items():
        dest = root / name / "gt" / "gt.txt"
        dest.parent.mkdir(parents=True, exist_ok=True)
        if name in BELT:
            digest = convert(annotation, dest, name, length)
            if digest != BELT[name]:
                raise ValueError("Unexpected belt labels")
        else:
            src = earth / name / "gt" / "gt.txt"
            if file_hash(src) != specs[name]["labels_sha256"]:
                raise ValueError("Unexpected truck labels")
            dest.write_bytes(src.read_bytes())
        (root / name / "seqinfo.ini").write_text(
            f"[Sequence]\nname={name}\nimDir=img1\nframeRate={fps}\nseqLength={length}\n"
            f"imWidth={width}\nimHeight={height}\nimExt=.jpg\n")


def matches(gt, det):
    """Maximum number of labels coverable with unmodified boxes at IoU >= .50."""
    if not len(gt) or not len(det):
        return 0
    start = np.maximum(gt[:, None, :2], det[:, :2])
    end = np.minimum(gt[:, None, 2:], det[:, 2:])
    overlap = np.maximum(0., end - start).prod(axis=2)
    areas = (gt[:, 2:] - gt[:, :2]).prod(axis=1)[:, None] + (det[:, 2:] - det[:, :2]).prod(axis=1)
    valid = overlap >= .5 * (areas - overlap)
    return int(valid[linear_sum_assignment(valid, maximize=True)].sum())


def coverage(out, root, name):
    source, category, _, _, _, length = SOURCES[name]
    raw = np.load(out / (source + ".npy"), allow_pickle=False)
    data = raw[(raw[:, 0] <= length) & (raw[:, 1] == category)]
    gt = np.loadtxt(root / name / "gt" / "gt.txt", delimiter=",", ndmin=2)
    gt[:, 2:4] -= 1
    gt[:, 4:6] += gt[:, 2:4]
    counts = dict(labels=len(gt), all_boxes=0, strong_boxes=0)
    for batch, labels_at_t in zip(frames(data, length), frames(gt, length), strict=True):
        counts["all_boxes"] += matches(labels_at_t[:, 2:6], batch[:, 2:6])
        counts["strong_boxes"] += matches(labels_at_t[:, 2:6], batch[batch[:, 6] > .5, 2:6])
    return counts


def compare(old, new):
    stats = changes(old, new, same_tracker=False)
    retained = (old.tracker >= 0) & (new.tracker >= 0)
    pairs = np.unique(np.column_stack((old.tracker[retained], new.tracker[retained])), axis=0)
    for index, key in enumerate(("split_ids", "merged_ids")):
        stats[key] = int((np.unique(pairs[:, index], return_counts=True)[1] > 1).sum())
    return stats


def regressions(scores, paired, counters, method):
    """Fail closed on regressions, including losses hidden by gains elsewhere."""
    before, now = scores["covryn"], scores[method]
    reasons = []
    for k in ("ocsort", "covryn"):
        if now[POOLED]["FP"] >= scores[k][POOLED]["FP"]:
            reasons.append(f"FP not below {k}")
    if now[POOLED]["recall"] < 67:
        reasons.append("recall below 67%")
    for name in (*PRIMARY, POOLED):
        for key in ("HOTA", "IDF1"):
            if now[name][key] < before[name][key]:
                reasons.append(f"{name} lower {key}")
        if name == POOLED:
            continue
        if now[name]["FP"] > before[name]["FP"]:
            reasons.append(f"{name} more FP")
        for key in ("lost", "split_ids", "merged_ids", "people_worse_IDSW", "people_worse_Frag"):
            if paired[method][name][key]:
                reasons.append(f"{name} {key}")
        if counters[name]["methods"][method].get("wrong_target"):
            reasons.append(f"{name} wrong promotion")
    return reasons


def score_group(root, out, names, workers):
    fn = partial(measure, root=root, target=out, group="industrial", names=names)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = dict(zip(METHODS, pool.map(fn, METHODS), strict=True))
    scores = {}
    for method, (values, _) in results.items():
        for v in values.values():
            v["recall"] = 100 * v["TP"] / (v["TP"] + v["FN"])
        scores[method] = values
    base = results["covryn"][1]
    paired = {key: {n: compare(base[n], runs[n]) for n in names}
              for key, (_, runs) in results.items() if key not in ("covryn", "ocsort", "bytetrack")}
    return scores, paired


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--earth", type=Path, required=True)
    parser.add_argument("--annotation", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    records = verify(OUT)
    root = OUT / "labels"
    labels(args.earth, args.annotation, root)
    scores, audit = score_group(root, OUT, PRIMARY, args.workers)
    trucks, _ = score_group(root, OUT, TRUCKS, args.workers)
    people, _ = score_group(root, OUT, ["man"], args.workers)
    report = dict(primary=scores, paired=audit,
                  trucks={k: v[POOLED] for k, v in trucks.items()},
                  person_diagnostic={k: v["man"] for k, v in people.items()},
                  coverage={n: coverage(OUT, root, n) for n in SOURCES},
                  combined_failures=regressions(scores, audit, records, "combined"))
    (OUT / "results.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
