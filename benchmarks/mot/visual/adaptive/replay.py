"""Write causal outputs before any evaluation. Input manifests contain no scores."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from functools import partial
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from examples.connectors.yolox import YOLOX_SHA

from ...run import file_hash
from ...setup_baselines import COMMITS
from ...trials.streams import frames
from ..holdout.inputs import digest
from ..returning.calibrate import MODEL
from ..returning.replay import write as original_write
from .features import CACHE, DEV, GROUPS, HERE, specs
from .identity import DIM
from .learned import WEIGHTS, load_model
from .policy import Comparison, METHODS, PRIMARY


def factory(group, spec):
    prior = json.loads(MODEL.read_bytes())["models"]
    fold = spec["sequence"] if group == "dev" else "full"
    model = load_model(group if group in DEV else "full")
    return Comparison(spec["width"], spec["height"], spec["fps"], prior[fold], model)


def write(file, t, tracks, group):
    # SportsMOT publishes zero-origin xywh. Keep the same origin as its labels.
    if group == "sports":
        tracks = [(x - 1, y - 1, r - 1, b - 1, k) for x, y, r, b, k in tracks]
    original_write(file, t, tracks, group == "kitti")


def replay(name, *, group, out):
    spec = specs(group)[name]
    length = spec["frames"]
    target = out / group
    policy = factory(group, spec)
    with np.load(target / (name + ".npz"), allow_pickle=False) as archive:
        data = dict(archive)
    source = digest(data)
    appearance = np.load(target / (name + ".features.npy"), allow_pickle=False)
    rows = data["rows"]
    if (appearance.shape != (len(rows), DIM) or not np.isfinite(appearance).all()
            or any(len(data[k]) != len(rows) for k in ("risk", "zoom", "other"))):
        raise ValueError("Misaligned evidence")
    if group in DEV:
        old = HERE.parent / "returning/results" / f"{group}.json"
        ref = json.loads(old.read_bytes())["sequences"][name]
        if ref["arrays_sha256"] != source:
            raise ValueError("Development input changed")
    paths = {k: target / k / "data" / (name + ".txt") for k in (*METHODS, "ocsort")}
    stats = {k: dict(withheld=0, adjusted=0, predictions=0) for k in METHODS}
    pos = controls = 0
    with ExitStack() as stack:
        files = {}
        for key, path in paths.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            files[key] = stack.enter_context(path.open("w", encoding="ascii", newline="\n"))
        frame_pairs = zip(frames(rows, length), frames(data["ocsort"], length), strict=True)
        for t, (current, control) in enumerate(frame_pairs, 1):
            if np.any(control[:, 0] != t) or np.any(current[:, 0] != t):
                raise ValueError("Frame order changed")
            write(files["ocsort"], t, control[:, 1:], group)
            controls += len(control)
            sl = slice(pos, pos + len(current))
            reports = policy.update(current, data["risk"][sl], data["zoom"][sl],
                                    data["other"][sl], appearance[sl])
            pos = sl.stop
            if reports.keys() != stats.keys():
                raise ValueError("Incomplete comparison")
            for key, report in reports.items():
                mask = report.keep
                boxes = report.boxes[mask]
                stats[key]["withheld"] += int((~mask).sum())
                stats[key]["adjusted"] += int((boxes != current[mask, 2:6]).any(axis=1).sum())
                stats[key]["predictions"] += len(report.predictions)
                output = [(*b, k) for b, k in zip(boxes, current[mask, 1], strict=True)]
                output.extend((*p[1:], p[0]) for p in report.predictions)
                write(files[key], t, output, group)
    if pos != len(rows) or controls != len(data["ocsort"]):
        raise ValueError("Unexpected trajectory lengths")
    hashes = {k: file_hash(p) for k, p in paths.items()}
    if group in DEV:
        for k in ("merged", "combined", "ocsort"):
            if hashes[k] != ref["output_sha256"][k]:
                raise ValueError(f"Prior control {k} changed on {name}")
    return dict(frames=length, detections=len(data["det"]), crops=len(rows),
                arrays_sha256=source, descriptor_sha256=digest({"features": appearance}),
                stats=stats, output_sha256=hashes)


def run(group, out, workers):
    names = list(specs(group))
    job = partial(replay, group=group, out=out)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        records = dict(zip(names, pool.map(job, names), strict=True))
    config = json.dumps(specs(group), sort_keys=True, separators=(",", ":"))
    manifest = dict(group=group, primary=PRIMARY, detector=YOLOX_SHA, ocsort=COMMITS["ocsort"],
                    weights_sha256=file_hash(WEIGHTS), risk_sha256=file_hash(MODEL),
                    sources_sha256=sha256(config.encode("ascii")).hexdigest(), sequences=records)
    path = out / group / "manifest.json"
    path.write_bytes(json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("ascii"))
    print(group, file_hash(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=GROUPS, required=True)
    parser.add_argument("--out", type=Path, default=CACHE)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    run(args.group, args.out, args.workers)
