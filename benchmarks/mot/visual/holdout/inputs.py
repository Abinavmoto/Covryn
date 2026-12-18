"""Extract paired MOT15 inputs without opening the ground truth."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.special import expit

from ...baselines import build_tracker
from ...run import file_hash
from ..extract import OUTPUT
from ..online import Online

SCENES = json.loads(Path(__file__).with_name("mot15.json").read_bytes())["sequences"]
CACHE = Path("benchmark-output/holdout")
ROOT = Path("data/2DMOT2015/train")


def detections(path, length):
    """Read MOT15 ACF margins. Columns 8 to 10 can contain world coordinates."""
    data = np.loadtxt(path, delimiter=",", ndmin=2)
    if (data.shape[1] != 10 or not np.isfinite(data).all()
            or np.any(data[:, 4:6] <= 0) or np.any(data[:, 0] != np.floor(data[:, 0]))
            or np.any((data[:, 0] < 1) | (data[:, 0] > length))):
        raise ValueError("Invalid MOT15 detection file")
    # Fixed scale, independent of other frames. Preserve order within each frame.
    xy = data[:, 2:4] - 1
    boxes = np.column_stack((xy, xy + data[:, 4:6], expit(data[:, 6] / 10)))
    for t in range(1, length + 1):
        frame = boxes[data[:, 0] == t]
        frame.flags.writeable = False
        yield frame


def digest(arrays):
    h = hashlib.sha256()
    for key in sorted(arrays):
        array = np.asarray(arrays[key], dtype="<f8", order="C")
        h.update(f"{key}:{array.shape}".encode("ascii"))
        h.update(array.tobytes())
    return h.hexdigest()


def check(path, expected):
    if file_hash(path) != expected:
        raise ValueError(f"Unexpected input {path}")


def metadata(folder, spec):
    # Original 2DMOT2015.zip lacks the metadata file needed by TrackEval.
    path = folder / "seqinfo.ini"
    if not path.exists():
        text = ("[Sequence]\nname={name}\nimDir=img1\nframeRate={fps}\nseqLength={frames}\n"
                "imWidth={width}\nimHeight={height}\nimExt=.jpg\n")
        path.write_bytes(text.format(**spec).encode("ascii"))
    check(path, spec["metadata_sha256"])


def extract(name, root, cache, models):
    spec = SCENES[name]
    width, height, fps = (spec[k] for k in ("width", "height", "fps"))
    folder = root / name
    metadata(folder, spec)
    path = folder / "det/det.txt"
    check(path, spec["detector_sha256"])
    online = Online(width, height, fps, models)
    control = build_tracker("ocsort", fps, width, height)
    blocks = {k: [] for k in ("rows", "risk", "zoom", "other", "ocsort")}
    images = hashlib.sha256()
    for t, det in enumerate(detections(path, spec["frames"]), 1):
        raw = (folder / "img1" / f"{t:06d}.jpg").read_bytes()
        images.update(raw)
        image = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_COLOR)
        rows, risk, _, zoom, other, _ = online.update(image, det)
        oc = control(det)
        paired = np.column_stack((np.full(len(oc), t), oc))
        for group, array in zip(blocks.values(), (rows, risk, zoom, other, paired), strict=True):
            group.append(array.copy())
    if images.hexdigest() != spec["jpeg_sha256"]:
        raise ValueError(f"Images changed for {name}")
    arrays = {k: np.concatenate(v) for k, v in blocks.items()}
    cache.mkdir(exist_ok=True, parents=True)
    np.savez(cache / (name + ".npz"), **arrays)
    print(name, digest(arrays), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--models", type=Path, default=OUTPUT / "models")
    parser.add_argument("--name", choices=SCENES)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    for name in [args.name] if args.name else SCENES:
        extract(name, args.root, args.cache, args.models)


if __name__ == "__main__":
    main()
