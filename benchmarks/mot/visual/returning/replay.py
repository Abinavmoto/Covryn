"""Replay fixed observations. No evaluation labels are opened in this stage."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from contextlib import ExitStack
from functools import partial
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path

import numpy as np

from examples.connectors.yolox import YOLOX_SHA

from ...run import file_hash, write_frame
from ...setup_baselines import COMMITS
from ...trials.streams import frames
from ..holdout.inputs import SCENES, digest
from .calibrate import MODEL
from .extract import CACHE, HERE

GROUPS = ("dev", "dance", "person", "kitti")


def specs(group):
    if group == "dev":
        return SCENES
    return json.loads((HERE / f"{group}.json").read_bytes())["sequences"]


def write(file, t, output, kitti):
    if not kitti:
        write_frame(file, t, output)
        return
    # Validate exactly the same invariants. KITTI uses zero-based corners.
    write_frame(StringIO(), t, output)
    for left, top, right, bottom, identity in output:
        file.write(f"{t - 1} {int(identity)} Pedestrian 0 0 -10 {left:.6f} {top:.6f} "
                   f"{right:.6f} {bottom:.6f} -1 -1 -1 -1000 -1000 -1000 -10 1\n")


def replay(name, *, group, out):
    from .policy import METHODS, PRIMARY, Comparison

    spec = specs(group)[name]
    width, height, fps, length = (spec[k] for k in ("width", "height", "fps", "frames"))
    target = out / group
    with np.load(target / (name + ".npz"), allow_pickle=False) as inp:
        blocks = dict(inp)
    rows, risk, zoom, other = (blocks[k] for k in ("rows", "risk", "zoom", "other"))
    models = json.loads(MODEL.read_bytes())
    fingerprint = digest(blocks)
    if group == "dev" and models["arrays_sha256"][name] != fingerprint:
        raise ValueError("Calibration source changed")
    if not (len(rows) == len(risk) == len(zoom) == len(other)):
        raise ValueError("Truncated observations or evidence")
    fold = name if group == "dev" else "full"
    model = models["models"][fold]
    if name in model["training"] or not set(model["training"]).issubset(SCENES):
        raise ValueError("Unexpected training overlap")
    policy = Comparison(width, height, fps, model)
    paths = {k: target / k / "data" / (name + ".txt") for k in (*METHODS, "ocsort")}
    stats = {k: dict(withheld=0, adjusted=0, predictions=0) for k in METHODS}
    counters = dict(returns=0, accepted_returns=0)
    pos = 0
    calibrated = []
    with ExitStack() as stack:
        files = {}
        for key, path in paths.items():
            path.parent.mkdir(parents=True, exist_ok=True)
            files[key] = stack.enter_context(path.open("w", encoding="ascii", newline="\n"))
        for t, (current, control) in enumerate(zip(frames(rows, length),
                                                  frames(blocks["ocsort"], length), strict=True), 1):
            if not np.all(current[:, 0] == t) or not np.all(control[:, 0] == t):
                raise ValueError("Frame alignment error")
            write(files["ocsort"], t, control[:, 1:], group == "kitti")
            sl = slice(pos, pos + len(current))
            result = policy.update(current, risk[sl], zoom[sl], other[sl])
            if result.keys() != stats.keys():
                raise ValueError("Incomplete comparison")
            calibrated.append(policy.probability.copy())
            counters["returns"] += int(policy.returning.sum())
            counters["accepted_returns"] += int((policy.returning & result[PRIMARY].keep).sum())
            for key, report in result.items():
                mask = report.keep
                boxes = report.boxes[mask]
                stat = stats[key]
                stat["withheld"] += int((~mask).sum())
                stat["adjusted"] += int(np.any(boxes != current[mask, 2:6], axis=1).sum())
                stat["predictions"] += len(report.predictions)
                output = [(*b, k) for b, k in zip(boxes, current[mask, 1], strict=True)]
                output.extend((*p[1:], p[0]) for p in report.predictions)
                write(files[key], t, output, group == "kitti")
            pos = sl.stop
    if pos != len(rows) or (len(blocks["ocsort"]) and blocks["ocsort"][-1, 0] > length):
        raise ValueError("Rows outside sequence")
    hashes = {k: file_hash(p) for k, p in paths.items()}
    if group == "dev":
        prior = json.loads((HERE.parent / "holdout/results/sensitivity.json").read_bytes())
        for key in ("merged", "ocsort"):
            if hashes[key] != prior["sequences"][name]["output_sha256"][key]:
                raise ValueError(f"Different {key} control on {name}")
    probs = np.column_stack((risk, np.concatenate(calibrated), 1. - rows[:, 7])).astype("<f8")
    np.save(target / (name + ".risk.npy"), probs, allow_pickle=False)
    return dict(frames=length, detections=len(blocks["det"]), crops=len(rows), fold=fold,
                arrays_sha256=fingerprint, output_sha256=hashes, stats=stats, **counters,
                risk_sha256=sha256(probs.tobytes()).hexdigest())


def run(group, out, workers):
    names = list(specs(group))
    with ProcessPoolExecutor(max_workers=workers) as pool:
        job = partial(replay, group=group, out=out)
        scenes = dict(zip(names, pool.map(job, names), strict=True))
    record = dict(group=group, detector=YOLOX_SHA, ocsort=COMMITS["ocsort"],
                  models_sha256=file_hash(MODEL), sequences=scenes)
    path = out / group / "manifest.json"
    path.write_bytes(json.dumps(record, sort_keys=True, separators=(",", ":")).encode("ascii"))
    print(group, file_hash(path))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=GROUPS, required=True)
    parser.add_argument("--out", type=Path, default=CACHE)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    run(args.group, args.out, args.workers)
