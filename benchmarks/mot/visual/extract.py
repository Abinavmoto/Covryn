"""Extract visual observations once, in frame order. This module never opens GT."""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2
import numpy as np

from ..run import file_hash
from ..trials.budget import Shortlist
from ..trials.forecast import RESULTS
from ..trials.streams import DEFAULT, frames, load
from .continuity import Continuity
from .ink import Ink
from .zoom import Zoom

OUTPUT = Path("benchmark-output/visual")
PARTS = ("zoom", "other")


def group(name):
    return "dense" if name.startswith("MOT20-") else "frcnn"


def inputs(cache, name):
    reference = json.loads((RESULTS / (group(name) + ".json")).read_bytes())["sequences"][name]
    for path, field in ((cache / (name + ".npy"), "features_sha256"),
                        (cache / (name + ".risk.npy"), "risk_sha256"),
                        (cache / "original/data" / (name + ".txt"), "original_sha256")):
        if file_hash(path) != reference[field]:
            raise ValueError(f"Source {field} differs on {name}")
    width, height, fps, rows = load(cache, name)
    risk = np.load(cache / (name + ".risk.npy"))
    meta = json.loads((cache / (name + ".json")).read_bytes())
    return width, height, fps, meta["frames"], rows, risk


def extract(name, part, images, cache, output, models):
    cv2.setNumThreads(1)
    width, height, fps, length, rows, risk = inputs(cache, name)
    if part == "zoom":
        verifier = Zoom(models / "yolox_nano.onnx")
        features = np.full((len(rows), 5), np.nan)
    else:
        from .semantic import Semantic
        stack = (Continuity(fps), Ink(fps), Semantic(fps), Semantic(fps, models / "nanodet.onnx"))
        features = np.full((len(rows), len(stack)), np.nan)
    selection = Shortlist(5)
    offset = total = 0
    digest = sha256()
    for t, current in enumerate(frames(rows, length), 1):
        chosen = selection.update(risk[offset:offset + len(current)])
        idx = chosen + offset
        selected = current[chosen]
        selected.flags.writeable = False
        data = (images / name / "img1" / f"{t:06d}.jpg").read_bytes()
        digest.update(data)
        image = None
        if len(chosen):
            image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if image is None or image.shape != (height, width, 3):
                raise ValueError(f"Incorrect frame {t} on {name}")
            image.flags.writeable = False
        if part == "zoom":
            features[idx] = verifier.update(image, selected)
        else:
            features[idx] = np.column_stack([s.update(t, image, selected) for s in stack])
        total += len(chosen)
        offset += len(current)
    if offset != len(rows) or total != len(rows) // 5:
        raise ValueError("Incomplete stream or query budget mismatch")
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{name}.{part}.npy"
    np.save(path, features)
    record = dict(name=name, frames=length, fps=fps, queries=total, rows=len(rows),
                  jpeg_sha256=digest.hexdigest(), features_sha256=file_hash(path))
    path.with_suffix(".json").write_text(json.dumps(record, indent=2) + "\n")
    print("Verified", name, part, length, total, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names", nargs="+")
    parser.add_argument("--part", choices=PARTS)
    parser.add_argument("--images", type=Path, required=True, help="Train directory containing sequence folders")
    parser.add_argument("--cache", type=Path, default=DEFAULT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--models", type=Path, default=OUTPUT / "models")
    args = parser.parse_args()
    for name in args.names:
        for part in ([args.part] if args.part else PARTS):
            extract(name, part, args.images, args.cache, args.output, args.models)


if __name__ == "__main__":
    main()
