"""Post-hoc baseline comparison on the previously scored PR27 detector streams."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from benchmarks.mot.baselines import build_tracker
from benchmarks.mot.run import file_hash, write_frame
from benchmarks.mot.setup_baselines import COMMITS
from benchmarks.mot.trials.streams import frames
from benchmarks.mot.visual.compare import POOLED
from benchmarks.mot.visual.field.replay import HERE, OUT, load, specs
from benchmarks.mot.visual.field.score import evaluate
from benchmarks.mot.visual.holdout.inputs import check, digest

METHODS = ("ocsort", "ocsort_byte", "bytetrack")
LOCK = "186f7299759b372b1e904d6990dc6c1c12f085099598c6d89dd1edb90039e8f7"


def replay(name, *, info, records, cache, target):
    spec, record = info[name], records[name]
    data = load(cache, name)
    if digest(data) != record["inputs"] or spec["frames"] != record["frames"]:
        raise ValueError(f"Different PR27 input on {name}")
    data["det"].flags.writeable = False
    detections = frames(data["det"], spec["frames"])
    original = frames(data["ocsort"], spec["frames"])
    outputs = {}
    for method in METHODS:
        update = build_tracker(method, spec["fps"], spec["width"], spec["height"])
        path = target / method / "data" / (name + ".txt")
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w", encoding="ascii", newline="") as writer:
            for t, (rows, reference) in enumerate(zip(detections, original, strict=True), 1):
                if np.any(rows[:, 0] != t):
                    raise ValueError(f"Out of order detections on {name}")
                reports = update(rows[:, 1:])
                if method == "ocsort" and not np.array_equal(reports, reference[:, 1:]):
                    raise ValueError(f"Changed OC-SORT reports on {name} frame {t}")
                write_frame(writer, t, reports)
        outputs[method] = file_hash(path)
    if outputs["ocsort"] != record["outputs"]["ocsort"]:
        raise ValueError(f"Changed OC-SORT file on {name}")
    return outputs


def measure(method, *, info, target, root):
    scores, _, events, gaps = evaluate(method, info=info, names=list(info), target=target, root=root)
    return dict(scores=scores, events=events, gaps=gaps)


def run(root, cache, out, workers):
    path = HERE / "frozen.json"
    check(path, LOCK)
    frozen = json.loads(path.read_bytes())
    records = frozen["sequences"]
    info = specs("holdout")
    if (set(records) != set(info) or frozen["ocsort"] != COMMITS["ocsort"]
            or frozen["specs"] != sha256(json.dumps(info, sort_keys=True).encode()).hexdigest()):
        raise ValueError("Different PR27 sequence list or OC-SORT revision")
    job = partial(replay, info=info, records=records, cache=cache, target=out)
    with ProcessPoolExecutor(workers) as pool:
        outputs = dict(zip(info, pool.map(job, info), strict=True))
        for name, spec in info.items():
            check(root / name / "seqinfo.ini", spec["metadata_sha256"])
            check(root / name / "gt/gt.txt", spec["labels_sha256"])
        score = partial(measure, info=info, target=out, root=root)
        results = dict(zip(METHODS, pool.map(score, METHODS), strict=True))
    prior = json.loads((HERE / "results/holdout.json").read_bytes())
    if prior["manifest_sha256"] != LOCK:
        raise ValueError("Different PR27 result manifest")
    report = dict(manifest_sha256=LOCK, commits=COMMITS, outputs=outputs)
    for metric in ("scores", "events", "gaps"):
        if results["ocsort"][metric] != prior[metric]["ocsort"]:
            raise ValueError(f"Changed PR27 OC-SORT {metric}")
        report[metric] = {key: results[key][metric] for key in METHODS}
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/dance/val"))
    parser.add_argument("--cache", type=Path, default=OUT / "holdout")
    parser.add_argument("--out", type=Path, default=OUT / "controls")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    report = run(args.root, args.cache, args.out, args.workers)
    (args.out / "results.json").write_bytes((json.dumps(report, indent=2, allow_nan=False) + "\n").encode("ascii"))
    for method in METHODS:
        for metric in ("scores", "events", "gaps"):
            print(method, metric, report[metric][method][POOLED])
