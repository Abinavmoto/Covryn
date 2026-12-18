"""Check sealed trajectories first, then open labels for TrackEval and paired audits."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

from ...dense import check_inputs
from ...evaluate import evaluate
from ...run import file_hash
from ...trials.paired import trace
from ...trials.streams import archive
from ..compare import POOLED, decision
from ..repairs.experiment import preservation, totals
from .cohorts import audit
from .inputs import CACHE, ROOT, SCENES, check
from .policy import METHODS, PRIMARY
from .replay import GROUPS

LOCK = json.loads(Path(__file__).with_name("lock.json").read_bytes())


def per_video(scores, reference):
    """Strictly lower FP and no regression on the other five measures."""
    failed = {}
    for name, old in reference.items():
        if name == POOLED:
            continue
        new = scores[name]
        if new["TP"] + new["FN"] != old["TP"] + old["FN"]:
            raise ValueError("Annotation counts differ")
        worse = ["FP"] if new["FP"] >= old["FP"] else []
        worse.extend(k for k in ("FN", "IDSW", "Frag") if new[k] > old[k])
        worse.extend(k for k in ("IDF1", "HOTA") if new[k] < old[k])
        if worse:
            failed[name] = worse
    return failed


def score_method(key, *, root, target, names, benchmark):
    return evaluate(root, target, names, [key], benchmark=benchmark,
                    include_tp=True, include_frag=True)[key]


def inspect_scene(name, *, root, target, benchmark, scores, records):
    scene = records[name]
    runs = {}
    for key in METHODS:
        run = trace(root, target, name, key, benchmark)
        if any(scores[key][name][k] != v for k, v in run.counts.items()):
            raise ValueError(f"Trace mismatch for {key} on {name}")
        runs[key] = run
        stat = scene["stats"][key]
        pred = run.status[scene["positions"][key]]
        if len(pred) != stat["predicted"]:
            raise ValueError("Prediction count differs")
        stat["prediction_TP"] = int((pred == 1).sum())
        stat["prediction_FP"] = int((pred == 0).sum())
        stat["prediction_ignored"] = int((pred < 0).sum())
    paired = {k: audit(runs["merged"], runs["majority"], runs["disputed"], v)
              for k, v in runs.items() if k not in ("merged", "majority")}
    del scene["positions"]
    return scene, paired


def run(group, root, out, workers):
    benchmark, names = GROUPS[group]
    target = out / group
    manifest = target / "manifest.json"
    check(manifest, LOCK[group])
    record = json.loads(manifest.read_bytes())
    if record["primary"] != LOCK["primary"] or PRIMARY != LOCK["primary"]:
        raise ValueError("Primary policy changed")
    scenes = record["sequences"]
    methods = (*METHODS, "ocsort")
    for name in names:
        for key in methods:
            path = target / key / "data" / (name + ".txt")
            check(path, scenes[name]["stats"][key]["output_sha256"])
    config = SCENES if group == "mot15" else archive(group)["sequences"]
    check_inputs(root, {n: config[n] for n in names}, names)
    inputs = dict(root=root, target=target, benchmark=benchmark)
    paired = {}
    with ProcessPoolExecutor(max_workers=workers) as pool:
        score = partial(score_method, names=names, **inputs)
        scores = dict(zip(methods, pool.map(score, methods), strict=True))
        inspect = partial(inspect_scene, records=scenes, scores=scores, **inputs)
        # Keep the worker inputs immutable while later jobs may still be queued.
        reports = list(pool.map(inspect, names))
    for name, (scene, audit_rows) in zip(names, reports, strict=True):
        scenes[name] = scene
        for key, row in audit_rows.items():
            paired.setdefault(key, {})[name] = row
    failures = decision({k: scores[k] for k in paired}, scores["merged"], scores["ocsort"])
    for key, rows in paired.items():
        rows[POOLED] = totals(rows, names)
        combined = rows[POOLED]
        checks = failures[key]
        checks["preservation"] = preservation(combined)
        if combined["isolated_vs_disputed"]:
            checks["preservation"].append("new isolated losses against disputed")
        checks["video_vs_ocsort"] = per_video(scores[key], scores["ocsort"])
        checks["video_vs_merged"] = per_video(scores[key], scores["merged"])
    if group == "frcnn":
        row = paired[PRIMARY][POOLED]
        if (row["majority_cohort"], row["disputed_cohort"], row["overlap"]) != (355, 13, 0):
            raise ValueError("Development gap cohorts changed")
    return dict(**record, lookahead=0, manifest_sha256=file_hash(manifest),
                scores=scores, paired=paired, failures=failures)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=GROUPS, required=True)
    parser.add_argument("--root", type=Path)
    parser.add_argument("--out", type=Path, default=CACHE)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--require-win", action="store_true")
    args = parser.parse_args()
    root = args.root or (ROOT if args.group == "mot15" else Path("data/MOT17/train"))
    result = run(args.group, root, args.out, args.workers)
    path = args.out / (args.group + ".json")
    path.write_bytes((json.dumps(result, indent=2, allow_nan=False) + "\n").encode("ascii"))
    print(path, result["scores"][PRIMARY][POOLED], result["failures"][PRIMARY])
    if args.require_win and any(result["failures"][PRIMARY].values()):
        raise SystemExit("Primary policy failed promotion criteria")
