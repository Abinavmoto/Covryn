"""Freeze tracker and control reports without loading annotations."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from examples.connectors.yolox import YOLOX_SHA

from ...run import file_hash, write_frame
from ...setup_baselines import COMMITS
from ...trials.streams import frames
from ..holdout.inputs import digest
from .control import CONTROLS, controls
from .extract import extract
from .policy import History, METHODS, PRIMARY

HERE = Path(__file__).parent
OUT = Path("benchmark-output/history")
PREFIX = 120


def specs(split):
    if split not in ("development", "holdout"):
        raise ValueError(split)
    directory = HERE if split == "holdout" else HERE.parent / "visibility"
    return json.loads((directory / "holdout.json").read_bytes())["sequences"]


def load(cache, name):
    with np.load(cache / (name + ".npz"), allow_pickle=False) as file:
        return {k: file[k] for k in ("rows", "det", "ocsort")}


def emit(data, spec):
    count = spec["frames"]
    policy = History()
    writers = {k: StringIO() for k in METHODS}
    baseline = controls(data["det"], spec)
    if digest({"ocsort": baseline["ocsort"]}) != digest({"ocsort": data["ocsort"]}):
        raise ValueError("Pinned OC-SORT replay differs")
    for key in CONTROLS:
        for t, output in enumerate(frames(baseline[key], count), 1):
            write_frame(writers[key], t, output[:, 1:])
    for t, rows in enumerate(frames(data["rows"], count), 1):
        if np.any(rows[:, 0] != t):
            raise ValueError("Unexpected frame order")
        for key, (mask, boxes) in policy.update(rows).items():
            tracks = ((*b, i) for b, i in zip(boxes[mask], rows[mask, 1], strict=True))
            write_frame(writers[key], t, tracks)
    return {k: out.getvalue().encode("ascii") for k, out in writers.items()}


def check_prefix(short, full, spec, outputs):
    expected = {k: v[v[:, 0] <= PREFIX] for k, v in full.items()}
    if digest(short) != digest(expected):
        raise ValueError("Cold-start evidence differs")
    streams = emit(short, dict(spec, frames=PREFIX))
    for k, stream in outputs.items():
        early = b"".join(row for row in stream.splitlines(keepends=True)
                         if int(row.split(b",", 1)[0]) <= PREFIX)
        if streams[k] != early:
            raise ValueError(f"Cold-start {k} differs")


def cold_start(name, spec, root, models):
    images = sha256()
    for t in range(1, PREFIX + 1):
        images.update((root / name / "img1" / f"{t:08d}.jpg").read_bytes())
    with TemporaryDirectory() as folder:
        short = dict(spec, frames=PREFIX, jpeg_sha256=images.hexdigest())
        extract(name, short, root / name, Path(folder), models)
        return load(Path(folder), name)


def run(name, *, split, action, cache, root, models, out):
    cv2.setNumThreads(1)
    spec = specs(split)[name]
    if action == "extract":
        extract(name, spec, root / name, cache, models)
        return
    data = load(cache, name)
    outputs = emit(data, spec)
    if split == "holdout":
        short = cold_start(name, spec, root, models)
        check_prefix(short, data, spec, outputs)
    else:
        ref = json.loads((HERE.parent / "visibility/frozen.json").read_bytes())
        for key in ("merged", "ocsort"):
            if sha256(outputs[key]).hexdigest() != ref["sequences"][name]["outputs"][key]:
                raise ValueError(f"Changed development control {name} {key}")
    for k, raw in outputs.items():
        path = out / k / "data" / (name + ".txt")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return dict(frames=spec["frames"], detections=len(data["det"]), observations=len(data["rows"]),
                inputs=digest(data), prefix_frames=PREFIX if split == "holdout" else 0,
                outputs={k: sha256(v).hexdigest() for k, v in outputs.items()})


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
    names = list(specs(args.split))
    with ProcessPoolExecutor(args.workers) as pool:
        records = dict(zip(names, pool.map(job, names), strict=True))
    if args.action == "freeze":
        record = dict(split=args.split, primary=PRIMARY, sequences=records,
                      ocsort=COMMITS["ocsort"], yolox=YOLOX_SHA, controls=CONTROLS,
                      specs=sha256(json.dumps(specs(args.split), sort_keys=True).encode()).hexdigest())
        path = out / "manifest.json"
        path.write_bytes((json.dumps(record, indent=2) + "\n").encode("ascii"))
        print(path, file_hash(path))
