"""Recompute a video prefix from pixels before opening any archived streams."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from io import StringIO
from pathlib import Path

import cv2
import numpy as np

from examples.connectors.yolox import YoloXNano

from ...baselines import build_tracker
from ...trials.budget import Shortlist
from ..extract import OUTPUT
from ..online import Online
from .identity import describe
from .policy import METHODS
from .replay import CACHE, GROUPS, factory, specs, write


def generate(name, group, root, models, length):
    """Start every tracker and reporting policy fresh, including on empty frames."""
    spec = specs(group)[name]
    width, height, fps = (spec[k] for k in ("width", "height", "fps"))
    digits, extension = spec.get("digits", 6), spec.get("extension", "jpg")
    detector = YoloXNano(models / "yolox_nano.onnx")
    online = Online(width, height, fps, models)
    online.budget = Shortlist(1)
    control = build_tracker("ocsort", fps, width, height)
    policy = factory(group, spec)
    streams = {k: [] for k in ("rows", "risk", "zoom", "other", "features", "ocsort", "det")}
    files = {k: StringIO() for k in (*METHODS, "ocsort")}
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
        features = describe(image, rows)
        values = (rows, risk, zoom, other, features,
                  np.column_stack((np.full(len(ref), t), ref)),
                  np.column_stack((np.full(len(det), t), det)))
        for parts, value in zip(streams.values(), values, strict=True):
            parts.append(value.copy())
        reports = policy.update(rows, risk, zoom, other, features)
        if reports.keys() != set(METHODS):
            raise ValueError(f"Incomplete comparison for {name} at frame {t}")
        write(files["ocsort"], t, ref, group)
        for key, report in reports.items():
            output = [(*box, identity) for box, identity in
                      zip(report.boxes[report.keep], rows[report.keep, 1], strict=True)]
            output.extend((*p[1:], p[0]) for p in report.predictions)
            write(files[key], t, output, group)
    return ({k: np.concatenate(parts) for k, parts in streams.items()},
            {k: file.getvalue().encode("ascii") for k, file in files.items()})


def check(name, *, group, root, models, out, frames):
    cv2.setNumThreads(1)
    length = min(frames, specs(group)[name]["frames"])
    actual, tracks = generate(name, group, root, models, length)
    target = out / group
    with np.load(target / (name + ".npz"), allow_pickle=False) as cache:
        blocks = dict(cache)
    if set(blocks) != set(actual) - {"features"}:
        raise ValueError(f"{name} archive has an unexpected set of streams")
    blocks["features"] = np.load(target / (name + ".features.npy"), allow_pickle=False)
    n = np.count_nonzero(blocks["rows"][:, 0] <= length)
    for key, archived in blocks.items():
        # Frame indices in the arrays are always one-based. Crop evidence
        # and descriptors follow the observation rows, including empty frames.
        if key in ("rows", "ocsort", "det"):
            expected = archived[archived[:, 0] <= length]
        else:
            if len(archived) != len(blocks["rows"]):
                raise ValueError(f"{name} {key} archive is misaligned")
            expected = archived[:n]
        value = actual[key]
        if value.shape != expected.shape or value.dtype != expected.dtype or value.tobytes() != expected.tobytes():
            raise ValueError(f"{name} {key} prefix differs from archived stream")
    last, separator = (length - 1, b" ") if group == "kitti" else (length, b",")
    for key, data in tracks.items():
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
