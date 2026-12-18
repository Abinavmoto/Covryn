"""Run one update at a time on actual pixels and compare to a frozen replay."""

import argparse
from io import StringIO
from itertools import islice, takewhile
import json
from pathlib import Path

import cv2

from ...run import load_frames, write_frame
from ...trials.forecast import RESULTS, model_for
from ...trials.streams import source
from ..extract import OUTPUT, group
from ..online import Online
from .policy import METHODS, Repair


def check(name, frames, images, data, models, out):
    from configparser import ConfigParser
    seq = source(data, group(name)) / name
    config = ConfigParser()
    config.read(seq / "seqinfo.ini")
    meta = config["Sequence"]
    width, height, fps, length = (meta.getint(k) for k in ("imWidth", "imHeight", "frameRate", "seqLength"))
    if not 1 <= frames <= length:
        raise ValueError("Choose a nonempty prefix within the video")
    scored = group(name) == "frcnn"
    fold, _ = model_for(name, json.loads((RESULTS / "risk_models.json").read_bytes()))
    live = Online(width, height, fps, models, scored=scored, fold=fold)
    repair = Repair(width, height, fps, scored=scored)
    files = {k: StringIO() for k in METHODS}
    predictions = dict.fromkeys(repair.bridges, 0)
    count = queried = 0
    # The detector reader groups source rows by frame. Only the current
    # detections, image and causal tracker state enter either update.
    stream = load_frames(seq / "det/det.txt", length)
    for t, det in enumerate(islice(stream, frames), 1):
        image = cv2.imread(str(images / name / "img1" / f"{t:06d}.jpg"))
        rows, risk, chosen, zoom, other, _ = live.update(image, det)
        count += len(rows)
        queried += len(chosen)
        for k, report in repair.update(rows, risk, zoom, other).items():
            keep = report.keep
            obs = [(*b, track) for b, track in zip(report.boxes[keep], rows[keep, 1], strict=True)]
            obs.extend((*p[1:], p[0]) for p in report.predictions)
            write_frame(files[k], t, obs)
            if k in predictions:
                predictions[k] += len(report.predictions)
    for key, buf in files.items():
        with (out / key / "data" / (name + ".txt")).open(encoding="ascii") as f:
            expected = "".join(takewhile(lambda row: int(row.split(",", 1)[0]) <= frames, f))
        if buf.getvalue() != expected:
            raise ValueError(f"{key} online trajectory differs from replay")
    return dict(name=name, frames=frames, observations=count, queries=queried, predictions=predictions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="MOT17-10-FRCNN")
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--models", type=Path, default=OUTPUT / "models")
    parser.add_argument("--out", type=Path, default=OUTPUT / "repairs")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    print(json.dumps(check(args.name, args.frames, args.images, args.data, args.models, args.out)))
