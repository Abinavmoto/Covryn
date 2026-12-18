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
from ..holdout.inputs import check
from ..returning.score import audit, measure
from .policy import PRIMARY, METHODS
from .replay import HERE, OUT, PREFIX, specs


def verify(split, target, root):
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
        for method, digest in record["outputs"].items():
            check(target / method / "data" / (name + ".txt"), digest)
    for name, row in info.items():
        check(root / name / "gt/gt.txt", row["labels_sha256"])
        check(root / name / "seqinfo.ini", row["metadata_sha256"])
    return list(info), file_hash(path)


def score(split, out, root, workers):
    target = out / split
    names, lock = verify(split, target, root)
    job = partial(measure, root=root, target=target, names=names, group="dance_new")
    with ProcessPoolExecutor(workers) as pool:
        results = dict(zip(METHODS, pool.map(job, METHODS), strict=True))
    scores = {k: result[0] for k, result in results.items()}
    controls = ("merged", "adaptive")
    paired = {ref: {k: audit(results[ref][1], results[k][1], names)
                    for k in METHODS if k not in (ref, "ocsort")} for ref in controls}
    failures = criteria(scores, paired["merged"])
    return dict(split=split, manifest_sha256=lock, primary=PRIMARY, lookahead=0,
                scores=scores, paired=paired, failures=failures,
                passed=not any(failures[PRIMARY].values()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("development", "holdout"), default="holdout")
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--root", type=Path, default=Path("data/dance/val"))
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--require-win", action="store_true")
    args = parser.parse_args()
    result = score(args.split, args.out, args.root, args.workers)
    path = args.out / (args.split + ".json")
    path.write_bytes((json.dumps(result, indent=2, allow_nan=False) + "\n").encode("ascii"))
    for key, values in result["scores"].items():
        print(key, values[POOLED])
    if args.require_win and not result["passed"]:
        raise SystemExit(1)
