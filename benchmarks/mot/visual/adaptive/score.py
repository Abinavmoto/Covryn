"""Audit frozen trajectories with TrackEval and matched person-frame comparisons."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from ...run import file_hash
from ..compare import POOLED, decision
from ..holdout.inputs import check
from ..holdout.score import per_video
from ..repairs.experiment import totals
from ..returning.calibrate import MODEL
from ..returning.diagnose import identity, people
from ..returning.score import audit, emissions, measure
from .features import CACHE, DEV, GROUPS, HERE, specs
from .learned import WEIGHTS
from .policy import METHODS, PRIMARY


def verify(group, target, root):
    # Verify the prediction lock before opening even one annotation file.
    path = target / "manifest.json"
    if group not in DEV:
        lock = json.loads((HERE / "lock.json").read_bytes())
        if lock["primary"] != PRIMARY:
            raise ValueError("Primary policy changed")
        check(path, lock[group])
    record = json.loads(path.read_bytes())
    spec = specs(group)
    config = json.dumps(spec, sort_keys=True, separators=(",", ":"))
    if (record["group"] != group or record["primary"] != PRIMARY
            or set(record["sequences"]) != set(spec)
            or sha256(config.encode("ascii")).hexdigest() != record["sources_sha256"]):
        raise ValueError("Changed protocol")
    check(WEIGHTS, record["weights_sha256"])
    check(MODEL, record["risk_sha256"])
    for name, row in record["sequences"].items():
        if set(row["output_sha256"]) != {*METHODS, "ocsort"}:
            raise ValueError("Incomplete outputs")
        for key, h in row["output_sha256"].items():
            check(target / key / "data" / (name + ".txt"), h)
    for name, info in spec.items():
        if group == "kitti":
            check(root / "gt/label_02" / (name + ".txt"), info["labels_sha256"])
        else:
            check(root / name / "gt/gt.txt", info["labels_sha256"])
            check(root / name / "seqinfo.ini", info["metadata_sha256"])
    if group == "kitti":
        seqmap = (root / "gt/evaluate_tracking.seqmap.training").read_text().splitlines()
        if {v.split()[0]: int(v.split()[3]) for v in seqmap} != {n: s["frames"] for n, s in spec.items()}:
            raise ValueError("Incorrect KITTI lengths")
    return record


def gaps(target, group, key, observed, candidate):
    """Evaluate returns by source observations, independent of inserted forecasts."""
    results = {}
    for name, spec in specs(group).items():
        base = emissions(target, group, name, "merged", observed[name])
        actual = emissions(target, group, name, key, candidate[name])
        if not np.array_equal(observed[name].keys, candidate[name].keys):
            raise ValueError("Person labels differ")
        counts = identity(base, actual, people(observed[name]), people(candidate[name]),
                          max(1, round(2.5 * spec["fps"])))
        results[name] = dict(counts)
    results[POOLED] = totals(results, list(results))
    return results


def criteria(scores, paired):
    secondary = {k: scores[k] for k in paired}
    failures = decision(secondary, scores["merged"], scores["ocsort"])
    for key, reasons in failures.items():
        for ref in ("ocsort", "merged"):
            reasons["videos_vs_" + ref] = per_video(scores[key], scores[ref])
        data = paired[key][POOLED]
        reasons["preservation"] = {k: data[k] for k in (
            "lost", "isolated", "changed_id", "people_worse_IDSW", "people_worse_Frag") if data[k]}
    return failures


def run(group, root, out, workers):
    target = out / group
    record = verify(group, target, root)
    names = list(specs(group))
    job = partial(measure, root=root, target=target, group=group, names=names)
    methods = (*METHODS, "ocsort")
    scores, paired, reentry, contrasts = {}, {}, {}, {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for key, (values, runs) in zip(methods, pool.map(job, methods), strict=True):
            scores[key] = values
            if key == "ocsort":
                continue
            if key == "merged":
                baseline = runs
                continue
            paired[key] = audit(baseline, runs, names)
            if key in ("combined", "unchanged_box"):
                contrasts[key] = runs
            if key in ("combined", "appearance", "verified_return", PRIMARY):
                reentry[key] = gaps(target, group, key, baseline, runs)
            if key == PRIMARY:
                main = runs
    fixed = {key: audit(rows, main, names) for key, rows in contrasts.items()}
    return dict(**record, manifest_sha256=file_hash(target / "manifest.json"),
                development=group in DEV, lookahead=0, scores=scores, paired=paired,
                primary_vs=fixed, returns=reentry, failures=criteria(scores, paired))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=GROUPS, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=CACHE)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--require-win", action="store_true")
    args = parser.parse_args()
    result = run(args.group, args.root, args.out, args.workers)
    path = args.out / (args.group + ".json")
    path.write_bytes((json.dumps(result, indent=2, allow_nan=False) + "\n").encode("ascii"))
    for key, values in result["scores"].items():
        print(key, values[POOLED])
    if args.require_win and any(result["failures"][PRIMARY].values()):
        raise SystemExit("Failed promotion criteria")
