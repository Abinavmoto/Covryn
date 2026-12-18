"""Extract inputs and freeze all causal tracker reports before reading labels."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path

import cv2
import numpy as np

from examples.connectors.yolox import YOLOX_SHA

from ...run import file_hash, write_frame
from ...setup_baselines import COMMITS
from ...trials.streams import frames
from ..history.extract import extract
from ..history.replay import PREFIX, cold_start, load
from ..holdout.inputs import digest
from ..movement import replay as previous
from .policy import Decisions, METHODS, PRIMARY

HERE = Path(__file__).parent
OUT = Path("benchmark-output/field")


def specs(split):
    if split == "development":
        return {**previous.specs("development"), **previous.specs("holdout")}
    if split != "holdout":
        raise ValueError(split)
    return json.loads((HERE / "holdout.json").read_bytes())["sequences"]


def emit(data, count):
    writers = {key: StringIO() for key in METHODS}
    live = Decisions()
    streams = [frames(data[key], count) for key in ("rows", "det", "ocsort")]
    for t, (rows, det, oc) in enumerate(zip(*streams, strict=True), 1):
        if any(np.any(a[:, 0] != t) for a in (rows, det, oc)):
            raise ValueError("Unexpected input order")
        rows.flags.writeable = det.flags.writeable = False
        write_frame(writers["ocsort"], t, oc[:, 1:])
        outputs = live.update(rows, det)
        if set(outputs) != set(METHODS) - {"ocsort"}:
            raise ValueError("Incomplete report set")
        for key, reports in outputs.items():
            write_frame(writers[key], t, reports)
    return {k: v.getvalue().encode("ascii") for k, v in writers.items()}


def validate_prefix(short, full, outputs):
    expected = {k: v[v[:, 0] <= PREFIX] for k, v in full.items()}
    if digest(short) != digest(expected) or not len(short["rows"]):
        raise ValueError("Missing or different prefix evidence")
    streams = emit(short, PREFIX)
    for key, output in outputs.items():
        early = b"".join(line for line in output.splitlines(keepends=True)
                         if int(line.split(b",", 1)[0]) <= PREFIX)
        if early != streams[key]:
            raise ValueError(f"Prefix mismatch for {key}")


def run(name, *, split, action, root, cache, models, out):
    cv2.setNumThreads(1)
    spec = specs(split)[name]
    if action == "extract":
        extract(name, spec, root / name, cache, models)
        return
    data = load(cache, name)
    outputs = emit(data, spec["frames"])
    if split == "holdout":
        validate_prefix(cold_start(name, spec, root, models), data, outputs)
    else:
        for study in ("movement", "history", "visibility"):
            lock = json.loads((HERE.parent / study / "frozen.json").read_bytes())
            if name in lock["sequences"]:
                break
        else:
            raise ValueError("No prior reference for " + name)
        for key in ("merged", "ocsort", "streak"):
            known = lock["sequences"][name]["outputs"]
            if key == "streak" and key not in known:
                continue
            if sha256(outputs[key]).hexdigest() != known[key]:
                raise ValueError(f"Changed development control {key} on {name}")
    for key, content in outputs.items():
        path = out / key / "data" / (name + ".txt")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    return dict(frames=spec["frames"], detections=len(data["det"]), observations=len(data["rows"]),
                inputs=digest(data), prefix_frames=PREFIX if split == "holdout" else 0,
                outputs={key: sha256(v).hexdigest() for key, v in outputs.items()})
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("extract", "freeze"))
    parser.add_argument("--split", choices=("development", "holdout"), default="holdout")
    parser.add_argument("--root", type=Path, default=Path("data/dance/val"))
    parser.add_argument("--models", type=Path, default=Path("benchmark-output/visual/models"))
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    out = args.out / args.split
    job = partial(run, split=args.split, action=args.action, root=args.root, models=args.models,
                  cache=args.cache or out, out=out)
    info = specs(args.split)
    with ProcessPoolExecutor(args.workers) as pool:
        records = dict(zip(info, pool.map(job, info), strict=True))
    if args.action == "freeze":
        record = dict(split=args.split, primary=PRIMARY, sequences=records,
                      ocsort=COMMITS["ocsort"], yolox=YOLOX_SHA,
                      specs=sha256(json.dumps(info, sort_keys=True).encode()).hexdigest())
        path = out / "manifest.json"
        path.write_bytes((json.dumps(record, indent=2) + "\n").encode("ascii"))
        print(path, file_hash(path))
