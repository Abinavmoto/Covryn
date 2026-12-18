"""Prepare current-frame evidence and freeze outputs without reading annotations."""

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

from examples.connectors.nanodet import MODEL_SHA256
from examples.connectors.yolox import YOLOX_SHA

from ...run import file_hash, write_frame
from ...setup_baselines import COMMITS
from ...trials.streams import frames
from ..adaptive.identity import DIM, describe
from ..adaptive.learned import WEIGHTS
from ..adaptive.replay import factory
from ..holdout.inputs import digest
from ..returning.calibrate import MODEL
from ..returning.extract import extract
from .policy import Continuity, METHODS, PRIMARY

HERE = Path(__file__).parent
OUT = Path("benchmark-output/visibility")
PREFIX = 120
DEV = ("dancetrack0073", "dancetrack0034")


def specs(split):
    if split == "development":
        earlier = json.loads((HERE.parent / "adaptive/dance_new.json").read_bytes())["sequences"]
        return {n: earlier[n] for n in DEV}
    if split != "holdout":
        raise ValueError(split)
    return json.loads((HERE / "holdout.json").read_bytes())["sequences"]


def generate(name, spec, root, models, cache):
    """Use the same one-pass detector and crop pipeline as the previous study."""
    cv2.setNumThreads(1)
    folder = root / name
    extract(name, spec, folder, cache, models)
    with np.load(cache / (name + ".npz"), allow_pickle=False) as archive:
        rows = archive["rows"]
    values = []
    for t, obs in enumerate(frames(rows, spec["frames"]), 1):
        if len(obs):
            path = folder / "img1" / f"{t:08d}.jpg"
            image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            values.append(describe(image, obs))
    features = np.vstack(values) if values else np.empty((0, DIM))
    np.save(cache / (name + ".features.npy"), features, allow_pickle=False)


def load(cache, name):
    with np.load(cache / (name + ".npz"), allow_pickle=False) as archive:
        data = dict(archive)
    data["features"] = np.load(cache / (name + ".features.npy"), allow_pickle=False)
    n = len(data["rows"])
    if (data["features"].shape != (n, DIM) or not np.isfinite(data["features"]).all()
            or any(len(data[k]) != n for k in ("risk", "zoom", "other"))):
        raise ValueError(f"Misaligned evidence for {name}")
    return data


def emit(data, spec):
    """Format output one frame at a time. Only current rows enter the policy."""
    count = spec["frames"]
    policy = Continuity(factory("dance_new", spec), spec["fps"])
    writers = {k: StringIO() for k in METHODS}
    pos = 0
    for t, (rows, control) in enumerate(zip(frames(data["rows"], count),
                                            frames(data["ocsort"], count), strict=True), 1):
        if np.any(rows[:, 0] != t) or np.any(control[:, 0] != t):
            raise ValueError("Unexpected frame order")
        sl = slice(pos, pos + len(rows))
        pos = sl.stop
        reports = policy.update(rows, *(data[k][sl] for k in ("risk", "zoom", "other", "features")))
        if set(reports) != set(METHODS) - {"ocsort"}:
            raise ValueError("Missing stream")
        write_frame(writers["ocsort"], t, control[:, 1:])
        for k, report in reports.items():
            if len(report.predictions):
                raise ValueError("Forecast entered observation-only study")
            mask = report.keep
            tracks = ((*b, i) for b, i in zip(report.boxes[mask], rows[mask, 1], strict=True))
            write_frame(writers[k], t, tracks)
    return {k: out.getvalue().encode("ascii") for k, out in writers.items()}


def prefix(data, length):
    n = np.count_nonzero(data["rows"][:, 0] <= length)
    return {k: v[v[:, 0] <= length] if k in ("det", "ocsort") else v[:n]
            for k, v in data.items()}


def check_prefix(short, full, spec, outputs):
    if digest(short) != digest(prefix(full, PREFIX)):
        raise ValueError("Cold-start evidence differs")
    streams = emit(short, dict(spec, frames=PREFIX))
    for k, stream in outputs.items():
        expected = b"".join(row for row in stream.splitlines(keepends=True)
                            if int(row.split(b",", 1)[0]) <= PREFIX)
        if streams[k] != expected:
            raise ValueError(f"Cold-start {k} differs")


def cold_start(name, spec, root, models):
    images = sha256()
    for t in range(1, PREFIX + 1):
        images.update((root / name / "img1" / f"{t:08d}.jpg").read_bytes())
    with TemporaryDirectory() as folder:
        short = dict(spec, frames=PREFIX, jpeg_sha256=images.hexdigest())
        generate(name, short, root, models, Path(folder))
        return load(Path(folder), name)


def run(name, *, split, action, cache, root, models, out):
    spec = specs(split)[name]
    if action == "extract":
        generate(name, spec, root, models, cache)
        return
    short = cold_start(name, spec, root, models) if split == "holdout" else None
    data = load(cache, name)
    outputs = emit(data, spec)
    if short is not None:
        check_prefix(short, data, spec, outputs)
    else:
        ref = json.loads((HERE.parent / "adaptive/results/dance_new.json").read_bytes())
        for key in ("merged", "ocsort", "adaptive", "geometry_only"):
            if sha256(outputs[key]).hexdigest() != ref["sequences"][name]["output_sha256"][key]:
                raise ValueError(f"Changed development control {name} {key}")
    for k, raw in outputs.items():
        path = out / k / "data" / (name + ".txt")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(raw)
    return dict(frames=spec["frames"], detections=len(data["det"]), observations=len(data["rows"]),
                inputs=digest(data), prefix_frames=PREFIX if short is not None else 0,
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
                      ocsort=COMMITS["ocsort"], yolox=YOLOX_SHA, nanodet=MODEL_SHA256,
                      risk=file_hash(MODEL), correction=file_hash(WEIGHTS),
                      specs=sha256(json.dumps(specs(args.split), sort_keys=True).encode()).hexdigest())
        path = out / "manifest.json"
        path.write_bytes((json.dumps(record, indent=2) + "\n").encode("ascii"))
        print(path, file_hash(path))
