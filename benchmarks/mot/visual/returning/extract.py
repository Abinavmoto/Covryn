"""Produce label-free, paired detector streams and current-frame crop evidence."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from examples.connectors.yolox import YoloXNano

from ...baselines import build_tracker
from ...trials.budget import Shortlist
from ..extract import OUTPUT
from ..holdout.inputs import ROOT, SCENES, digest
from ..online import Online

CACHE = Path("benchmark-output/returning")
HERE = Path(__file__).parent


def extract(name, spec, folder, out, models):
    width, height, fps = (spec[k] for k in ("width", "height", "fps"))
    online = Online(width, height, fps, models)
    online.budget = Shortlist(1)
    oc = build_tracker("ocsort", fps, width, height)
    detector = YoloXNano(models / "yolox_nano.onnx")
    images, stream = sha256(), sha256()
    blocks = {k: [] for k in ("rows", "risk", "zoom", "other", "ocsort", "det")}
    digits = spec.get("digits", 6)
    extension = spec.get("extension", "jpg")
    for t in range(1, spec["frames"] + 1):
        raw = (folder / "img1" / f"{t:0{digits}d}.{extension}").read_bytes()
        images.update(raw)
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        people = [(*d["bbox"], d["confidence"]) for d in detector.detect(image, threshold=.1)
                  if d["class_id"] == 0]
        det = np.array(people, dtype="<f8").reshape(-1, 5)
        det.flags.writeable = False
        stream.update(len(det).to_bytes(4, "little"))
        stream.update(det.tobytes())
        rows, risk, _, zoom, other, _ = online.update(image, det)
        ref = oc(det)
        values = (rows, risk, zoom, other, np.column_stack((np.full(len(ref), t), ref)),
                  np.column_stack((np.full(len(det), t), det)))
        for group, array in zip(blocks.values(), values, strict=True):
            group.append(array.copy())
    if images.hexdigest() != spec["jpeg_sha256"]:
        raise ValueError("Image digest differs from source")
    if "arrays_sha256" in spec:
        previous = json.loads((HERE.parent / "holdout/results/sensitivity.json").read_bytes())
        if stream.hexdigest() != previous["sequences"][name]["detections_sha256"]:
            raise ValueError("YOLOX development inputs differ from prior replay")
    arrays = {k: np.concatenate(v) for k, v in blocks.items()}
    out.mkdir(exist_ok=True, parents=True)
    path = out / (name + ".npz")
    np.savez(path.with_suffix(".partial.npz"), **arrays)
    path.with_suffix(".partial.npz").replace(path)
    print(name, digest(arrays), stream.hexdigest(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--spec", type=Path)
    parser.add_argument("--name")
    parser.add_argument("--out", type=Path, default=CACHE / "dev")
    parser.add_argument("--models", type=Path, default=OUTPUT / "models")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    specs = json.loads(args.spec.read_bytes())["sequences"] if args.spec else SCENES
    for key in [args.name] if args.name else specs:
        extract(key, specs[key], args.root / key, args.out, args.models)
