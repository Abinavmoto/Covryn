"""Read labels only after checking the stored manifest and every output digest."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

from ...run import file_hash
from ..adaptive.score import criteria
from ..compare import POOLED
from ..holdout.inputs import check, digest
from ..returning.score import audit, measure
from .limits import limits
from .policy import PRIMARY, METHODS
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


def target_failures(scores, paired):
    failures = criteria(scores, paired)
    for key in paired:
        pooled = scores[key][POOLED]
        failures[key]["below_67_percent"] = 100 * pooled["TP"] < 67 * (pooled["TP"] + pooled["FN"])
    return failures


def score(split, out, root, workers, cache=None):
    target = out / split
    cache = cache or target
    names, lock = verify(split, target, root, cache)
    job = partial(measure, root=root, target=target, names=names, group="dance_new")
    with ProcessPoolExecutor(workers) as pool:
        results = dict(zip(METHODS, pool.map(job, METHODS), strict=True))
    scores = {k: result[0] for k, result in results.items()}
    paired = {k: audit(results["merged"][1], results[k][1], names)
              for k in METHODS if k not in ("merged", "ocsort")}
    failures = target_failures(scores, paired)
    bounds = {n: limits(target, root, n, results["merged"][1][n], scores["ocsort"][n]["FP"])
              for n in names}
    return dict(split=split, manifest_sha256=lock, primary=PRIMARY, lookahead=0,
                scores=scores, paired=paired, failures=failures, removal_limits=bounds,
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
