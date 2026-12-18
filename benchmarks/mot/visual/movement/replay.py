"""Build and lock paired current-frame decisions before evaluating their quality."""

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
from ..history import replay as previous
from ..history.extract import extract
from ..holdout.inputs import digest
from .flow import extract_flow
from .policy import Decisions, PRIMARY, METHODS

HERE = Path(__file__).parent
OUT = Path("benchmark-output/movement")
PREFIX = previous.PREFIX


def specs(split):
    if split == "development":
        return {**previous.specs("development"), **previous.specs("holdout")}
    if split != "holdout":
        raise ValueError(split)
    return json.loads((HERE / "holdout.json").read_bytes())["sequences"]


def load(cache, name):
    data = previous.load(cache, name)
    data["flow"] = np.load(cache / (name + ".npy"), allow_pickle=False)
    if len(data["flow"]) != len(data["rows"]):
        raise ValueError("Misaligned flow grid")
    return data


def emit(data, count):
    writers = {k: StringIO() for k in METHODS}
    live = Decisions()
    position = 0
    for t, (rows, baseline) in enumerate(zip(frames(data["rows"], count),
                                             frames(data["ocsort"], count), strict=True), 1):
        if np.any(rows[:, 0] != t) or np.any(baseline[:, 0] != t):
            raise ValueError("Unexpected frame order")
        write_frame(writers["ocsort"], t, baseline[:, 1:])
        reports = live.update(rows, data["flow"][position:position + len(rows)])
        position += len(rows)
        if set(reports) != set(METHODS) - {"ocsort"}:
            raise ValueError("Incomplete update")
        for key, (mask, boxes) in reports.items():
            pairs = zip(boxes[mask], rows[mask, 1], strict=True)
            write_frame(writers[key], t, ((*b, k) for b, k in pairs))
    return {k: v.getvalue().encode("ascii") for k, v in writers.items()}


def check_prefix(short, full, outputs):
    mask = full["rows"][:, 0] <= PREFIX
    expected = {k: v[mask] if k == "flow" else v[v[:, 0] <= PREFIX] for k, v in full.items()}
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
    folder = root / name
    if action == "extract":
        extract(name, spec, folder, cache, models)
        rows = previous.load(cache, name)["rows"]
        np.save(cache / (name + ".npy"), extract_flow(folder, spec, rows), allow_pickle=False)
        return
    data = load(cache, name)
    outputs = emit(data, spec["frames"])
    if split == "holdout":
        short = previous.cold_start(name, spec, root, models)
        h = sha256()
        for t in range(1, PREFIX + 1):
            h.update((folder / "img1" / f"{t:08d}.jpg").read_bytes())
        info = dict(spec, frames=PREFIX, jpeg_sha256=h.hexdigest())
        short["flow"] = extract_flow(folder, info, short["rows"])
        check_prefix(short, data, outputs)
    else:
        study = "history" if name in previous.specs("holdout") else "visibility"
        ref = json.loads((HERE.parent / study / "frozen.json").read_bytes())
        for key in ("merged", "ocsort"):
            if sha256(outputs[key]).hexdigest() != ref["sequences"][name]["outputs"][key]:
                raise ValueError(f"Different development control {key} on {name}")
    for k, content in outputs.items():
        path = out / k / "data" / (name + ".txt")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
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
