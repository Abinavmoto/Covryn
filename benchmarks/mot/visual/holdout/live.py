"""Compare immediate output on MOT15 images to the locked two-stage replay."""

import argparse
from hashlib import sha256
from io import StringIO
from pathlib import Path

import cv2

from ...baselines import build_tracker
from ...run import file_hash, write_frame
from ..extract import OUTPUT
from ..online import Online
from .inputs import CACHE, ROOT, SCENES, detections
from .policy import METHODS, Comparison


def live(name, root, models, out):
    spec = SCENES[name]
    width, height, fps = (spec[k] for k in ("width", "height", "fps"))
    online = Online(width, height, fps, models)
    oc = build_tracker("ocsort", fps, width, height)
    compare = Comparison(width, height, fps)
    checks = {k: sha256() for k in (*METHODS, "ocsort")}
    scene = root / name
    for t, det in enumerate(detections(scene / "det/det.txt", spec["frames"]), 1):
        image = cv2.imread(str(scene / "img1" / f"{t:06d}.jpg"))
        rows, risk, _, zoom, other, _ = online.update(image, det)
        reports = compare.update(rows, risk, zoom, other)
        for key, checksum in checks.items():
            if key == "ocsort":
                output = oc(det)
            else:
                report = reports[key]
                output = [(*b, k) for b, k in zip(report.boxes[report.keep], rows[report.keep, 1],
                                                   strict=True)]
                output.extend((*p[1:], p[0]) for p in report.predictions)
            frame = StringIO()
            write_frame(frame, t, output)
            checksum.update(frame.getvalue().encode("ascii"))
    for k, checksum in checks.items():
        if checksum.hexdigest() != file_hash(out / "mot15" / k / "data" / (name + ".txt")):
            raise ValueError(f"Live {k} diverged from replay for {name}")
    print("Matched", name, spec["frames"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, default=CACHE)
    parser.add_argument("--models", type=Path, default=OUTPUT / "models")
    parser.add_argument("--name", choices=SCENES)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    for name in [args.name] if args.name else SCENES:
        live(name, args.root, args.models, args.out)
