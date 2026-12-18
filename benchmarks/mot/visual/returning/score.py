"""Score only frozen outputs. No thresholds are selected by this module."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from ...evaluate import _summary
from ...run import file_hash
from ...trials.paired import assignment, changes
from ..calibrate import metrics
from ..compare import POOLED, decision
from ..holdout.inputs import check
from ..holdout.score import per_video
from ..repairs.cohort import _holes, _positions
from ..repairs.experiment import totals
from .calibrate import MODEL
from .extract import CACHE, HERE
from .replay import GROUPS, specs


def dataset(group, root, target, names, methods):
    from trackeval.datasets import Kitti2DBox, MotChallenge2DBox

    config = dict(TRACKERS_FOLDER=str(target), TRACKERS_TO_EVAL=list(methods),
                  CLASSES_TO_EVAL=["pedestrian"], PRINT_CONFIG=False)
    if group == "kitti":
        ds = Kitti2DBox(dict(**config, GT_FOLDER=str(root / "gt"), SPLIT_TO_EVAL="training"))
        if set(ds.seq_list) != set(names):
            raise ValueError("Different KITTI sequence map")
        return ds, "KITTI"
    benchmark = "MOT15" if group == "dev" else "MOT17"
    return MotChallenge2DBox(dict(**config, GT_FOLDER=str(root), BENCHMARK=benchmark,
                                  SPLIT_TO_EVAL="train", SKIP_SPLIT_FOL=True,
                                  SEQ_INFO=dict.fromkeys(names), DO_PREPROC=True)), benchmark


def scoring():
    from trackeval.metrics import HOTA, CLEAR, Identity
    return (HOTA(), CLEAR({"THRESHOLD": .5, "PRINT_CONFIG": False}),
            Identity({"THRESHOLD": .5, "PRINT_CONFIG": False}))


def measure(method, *, root, target, group, names):
    ds, benchmark = dataset(group, root, target, names, [method])
    suite = scoring()
    values, runs = {}, {}
    for name in names:
        raw = ds.get_raw_seq_data(method, name)
        data = ds.get_preprocessed_seq_data(raw, "pedestrian")
        values[name] = {m.get_name(): m.eval_sequence(data) for m in suite}
        if method != "ocsort":
            runs[name] = assignment(raw, data, benchmark, name, method)
    pooled = {}
    for metric in suite:
        key = metric.get_name()
        pooled[key] = metric.combine_sequences({n: values[n][key] for n in sorted(names)})
    values[POOLED] = pooled
    scores = {n: _summary(v, include_tp=True, include_frag=True) for n, v in values.items()}
    return scores, runs


def audit(baseline, variant, names):
    per_video_counts = {}
    for name in names:
        old, new = baseline[name], variant[name]
        counts = changes(old, new, same_tracker=True)
        counts["isolated"] = len(_holes(old, new, _positions(old, new)))
        per_video_counts[name] = counts
    per_video_counts[POOLED] = totals(per_video_counts, names)
    return per_video_counts


def risk_scores(target, records, baseline):
    """Compare calibration for the exact same underlying merged reports."""
    samples = {}
    for name, run in baseline.items():
        table = np.load(target / (name + ".risk.npy"), allow_pickle=False)
        if (table.shape != (len(run.status), 3)
                or sha256(table.tobytes()).hexdigest() != records[name]["risk_sha256"]):
            raise ValueError("Misaligned or changed risk predictions")
        valid = run.status >= 0
        samples[name] = np.column_stack((run.status[valid] == 0, table[valid]))
    samples[POOLED] = np.concatenate(list(samples.values()))
    results = {}
    for name, data in samples.items():
        if len(data):
            y, old, new, inverse = data.T
            results[name] = dict(original=metrics(y, old), calibrated=metrics(y, new),
                                 one_minus_confidence=metrics(y, inverse))
    return results


def emissions(target, group, name, key, run):
    """Join raw tracker reports, including ignored rows, to CLEAR status."""
    path = target / key / "data" / (name + ".txt")
    if not path.stat().st_size and not len(run.status):
        return {}
    matrix = np.loadtxt(path, usecols=(0, 1), ndmin=2, dtype=int,
                        delimiter=None if group == "kitti" else ",")
    if group == "kitti":
        matrix[:, 0] += 1
    result = dict(zip(map(tuple, matrix), run.status, strict=True))
    if len(result) != len(run.status):
        raise ValueError("Repeated identity in one frame")
    return result


def reentries(old, now, memory):
    """Distinguish observed re-entries from predictions and first sightings."""
    last, before, after = {}, [], []
    for (t, identity), status in old.items():
        if identity in last and 1 < t - last[identity] <= memory:
            before.append(status)
            if (t, identity) in now:
                after.append(now[t, identity])
        last[identity] = t
    forecast = [v for k, v in now.items() if k not in old]
    counts = {"returns": len(before), "accepted_returns": len(after)}
    for part, values in (("original", before), ("accepted", after), ("forecast", forecast)):
        for label, value in (("TP", 1), ("FP", 0), ("ignored", -1)):
            counts[f"{part}_{label}"] = values.count(value)
    return counts


def verify(group, target, root):
    from .policy import METHODS, PRIMARY

    path = target / "manifest.json"
    lock = json.loads((HERE / "lock.json").read_bytes())
    if lock["primary"] != PRIMARY:
        raise ValueError("Primary policy changed")
    check(path, lock[group])
    record = json.loads(path.read_bytes())
    check(MODEL, record["models_sha256"])
    spec = specs(group)
    if set(spec) != set(record["sequences"]) or record["group"] != group:
        raise ValueError("Incomplete group")
    for name, row in record["sequences"].items():
        if set(row["output_sha256"]) != {*METHODS, "ocsort"}:
            raise ValueError("Incomplete method list")
        for key, checksum in row["output_sha256"].items():
            check(target / key / "data" / (name + ".txt"), checksum)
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


def run(group, root, out, workers):
    from .policy import METHODS, PRIMARY

    target = out / group
    record = verify(group, target, root)
    names = list(specs(group))
    methods = (*METHODS, "ocsort")
    job = partial(measure, root=root, target=target, names=names, group=group)
    scores, paired, returns = {}, {}, {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for key, (values, runs) in zip(methods, pool.map(job, methods), strict=True):
            scores[key] = values
            if key == "merged":
                baseline = runs
            elif key == PRIMARY:
                for name, spec in specs(group).items():
                    old = emissions(target, group, name, "merged", baseline[name])
                    new = emissions(target, group, name, key, runs[name])
                    row = reentries(old, new, max(1, round(2.5 * spec["fps"])))
                    for k in ("returns", "accepted_returns"):
                        if row[k] != record["sequences"][name][k]:
                            raise ValueError("Return cohort changed")
                    returns[name] = row
                returns[POOLED] = totals(returns, names)
            if key not in ("merged", "ocsort"):
                paired[key] = audit(baseline, runs, names)
    failures = decision({k: scores[k] for k in paired}, scores["merged"], scores["ocsort"])
    for key, fail in failures.items():
        for reference in ("ocsort", "merged"):
            fail["videos_vs_" + reference] = per_video(scores[key], scores[reference])
        row = paired[key][POOLED]
        fail["preservation"] = {k: row[k] for k in ("lost", "isolated", "changed_id",
                                                     "people_worse_IDSW", "people_worse_Frag") if row[k]}
    return dict(**record, manifest_sha256=file_hash(target / "manifest.json"), primary=PRIMARY,
                lookahead=0, development=group == "dev", scores=scores, failures=failures,
                returns=returns, paired=paired,
                calibration=risk_scores(target, record["sequences"], baseline))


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
    for k, v in result["scores"].items():
        print(k, v[POOLED])
    if args.require_win and any(result["failures"][result["primary"]].values()):
        raise SystemExit("Failed promotion criteria")
