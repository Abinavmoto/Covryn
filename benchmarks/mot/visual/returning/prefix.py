"""Replay only the first N images, then check the archived prefix without labels."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from io import StringIO
import json
from pathlib import Path

import cv2
import numpy as np

from examples.connectors.yolox import YoloXNano

from ...baselines import build_tracker
from ...trials.budget import Shortlist
from ..extract import OUTPUT
from ..holdout.inputs import SCENES
from ..online import Online
from .calibrate import MODEL
from .extract import CACHE
from .policy import METHODS, Comparison
from .replay import GROUPS, specs, write


def generate(name, group, root, models, length):
    """Run from a cold start. No archived detections, verifier rows or tracks enter here."""
    spec = specs(group)[name]
    width, height, fps = (spec[k] for k in ("width", "height", "fps"))
    fold = name if group == "dev" else "full"
    model = json.loads(MODEL.read_bytes())["models"][fold]
    if name in model["training"] or not set(model["training"]).issubset(SCENES):
        raise ValueError("Unexpected training overlap")
    detector = YoloXNano(models / "yolox_nano.onnx")
    online = Online(width, height, fps, models)
    online.budget = Shortlist(1)
    control = build_tracker("ocsort", fps, width, height)
    policy = Comparison(width, height, fps, model)
    streams = {k: [] for k in ("rows", "risk", "zoom", "other", "ocsort", "det", "probability")}
    files = {k: StringIO() for k in (*METHODS, "ocsort")}
    digits, extension = spec.get("digits", 6), spec.get("extension", "jpg")
    for t in range(1, length + 1):
        path = root / name / "img1" / f"{t:0{digits}d}.{extension}"
        image = cv2.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Cannot decode {path}")
        people = [(*d["bbox"], d["confidence"]) for d in detector.detect(image, threshold=.1)
                  if d["class_id"] == 0]
        det = np.array(people, dtype="<f8").reshape(-1, 5)
        det.flags.writeable = False
        rows, risk, _, zoom, other, _ = online.update(image, det)
        ref = control(det)
        reports = policy.update(rows, risk, zoom, other)
        values = (rows, risk, zoom, other, np.column_stack((np.full(len(ref), t), ref)),
                  np.column_stack((np.full(len(det), t), det)), policy.probability)
        for series, value in zip(streams.values(), values, strict=True):
            series.append(value.copy())
        write(files["ocsort"], t, ref, group == "kitti")
        for key in METHODS:
            report = reports[key]
            output = [(*b, k) for b, k in zip(report.boxes[report.keep], rows[report.keep, 1],
                                               strict=True)]
            output.extend((*p[1:], p[0]) for p in report.predictions)
            write(files[key], t, output, group == "kitti")
    return ({key: np.concatenate(parts) for key, parts in streams.items()},
            {key: file.getvalue().encode("ascii") for key, file in files.items()})


def check(name, *, group, root, models, out, frames):
    cv2.setNumThreads(1)
    length = min(frames, specs(group)[name]["frames"])
    actual, tracks = generate(name, group, root, models, length)
    target = out / group
    with np.load(target / (name + ".npz"), allow_pickle=False) as cache:
        blocks = dict(cache)
    if set(blocks) != set(actual) - {"probability"}:
        raise ValueError(f"{name} archive has an unexpected set of streams")
    n = np.count_nonzero(blocks["rows"][:, 0] <= length)
    for key, archived in blocks.items():
        # Frame numbers are 1-based in the cache, even for KITTI.
        expected = archived[archived[:, 0] <= length] if key in ("rows", "ocsort", "det") else archived[:n]
        value = actual[key]
        if value.shape != expected.shape or value.dtype != expected.dtype or value.tobytes() != expected.tobytes():
            raise ValueError(f"{name} {key} prefix differs from archived stream")
    probabilities = np.column_stack((actual["risk"], actual["probability"],
                                     1. - actual["rows"][:, 7])).astype("<f8")
    expected = np.load(target / (name + ".risk.npy"), allow_pickle=False)[:n]
    if probabilities.shape != expected.shape or probabilities.tobytes() != expected.tobytes():
        raise ValueError(f"{name} calibrated risk prefix differs from replay")
    for key, data in tracks.items():
        last = length - 1 if group == "kitti" else length
        separator = b" " if group == "kitti" else b","
        with (target / key / "data" / (name + ".txt")).open("rb") as file:
            expected = b"".join(line for line in file if int(line.partition(separator)[0]) <= last)
        if data != expected:
            raise ValueError(f"{name} {key} track prefix differs from replay")
    return length


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--group", choices=GROUPS, required=True)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=20)
    parser.add_argument("--out", type=Path, default=CACHE)
    parser.add_argument("--models", type=Path, default=OUTPUT / "models")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--name", help="Check a single sequence within the group")
    args = parser.parse_args()
    if args.frames < 1 or args.workers < 1:
        parser.error("Choose positive frame and worker counts")
    names = list(specs(args.group))
    if args.name is not None:
        if args.name not in names:
            parser.error("Unknown sequence for this group")
        names = [args.name]
    job = partial(check, group=args.group, root=args.root, models=args.models,
                  out=args.out, frames=args.frames)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        count = sum(pool.map(job, names))
    print(f"Matched {len(names)} sequences, {count} frames and {len(METHODS) + 1} methods")
