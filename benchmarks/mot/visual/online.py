"""Exercise all verifiers in one update using only live, current-frame inputs."""

import argparse
import json
from pathlib import Path
from time import perf_counter_ns

import cv2
import numpy as np
from covryn import MultiObjectTracker

from ..run import load_frames
from ..trials.budget import Shortlist
from ..trials.forecast import RESULTS, model_for
from ..trials.risk import Risk
from ..trials.streams import DEFAULT, source
from .compare import read_features
from .confirm import Confirmation
from .continuity import Continuity
from .extract import OUTPUT, inputs, group
from .ink import Ink
from .policy import Policies
from .semantic import Semantic
from .zoom import Zoom


class Online:
    """Research only. Call once per frame, including empty detection arrays."""

    def __init__(self, width, height, fps, models, *, scored=True, fold="full"):
        self.shape = height, width, 3
        self.fps = fps
        self.tracker = MultiObjectTracker.for_video(
            width=width, height=height, fps=fps, shared_motion=scored, dense=not scored, unscored=not scored)
        model = json.loads((RESULTS / "risk_models.json").read_bytes())[fold]
        self.risk = Risk(width, height, fps, scored=scored, model=model)
        self.budget = Shortlist(5)
        self.zoom = Zoom(models / "yolox_nano.onnx")
        self.checks = (Continuity(fps), Ink(fps), Semantic(fps), Semantic(fps, models / "nanodet.onnx"))
        self.policies = Policies()
        self.confirmation = Confirmation()
        self.frame = 0

    def update(self, image, detections):
        if image.shape != self.shape or image.dtype != np.uint8:
            raise ValueError("Supply the current BGR image at the configured dimensions")
        boxes = detections[:, :4].tolist()
        tracks = self.tracker.update(self.frame / self.fps, boxes, scores=detections[:, 4].tolist(),
                                     class_ids=[1] * len(boxes))
        self.frame += 1
        links = {a.track_id: a.detection_index for a in self.tracker.associations()}
        rows = np.array([(self.frame, t.id, *t.bbox, 1, t.confidence, *boxes[links[t.id]],
                          round(t.age_s * self.fps) + 1) for t in tracks if t.confirmed and t.observed],
                        dtype=float).reshape(-1, 13)
        risk = self.risk.update(rows)
        chosen = self.budget.update(risk)
        zoom = np.full((len(rows), 5), np.nan)
        other = np.full((len(rows), 4), np.nan)
        selected = rows[chosen]
        zoom[chosen] = self.zoom.update(image, selected)
        other[chosen] = np.column_stack([s.update(self.frame, image, selected) for s in self.checks])
        alternatives = self.policies.update(rows, risk, zoom, other)
        for key, keep in self.confirmation.update(rows[:, 1], alternatives).items():
            alternatives[key] = (keep, rows[:, 2:6])
        return rows, risk, chosen, zoom, other, alternatives


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="MOT17-09-FRCNN")
    parser.add_argument("--frames", type=int, default=100)
    parser.add_argument("--images", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--visual", type=Path, default=OUTPUT)
    parser.add_argument("--cache", type=Path, default=DEFAULT)
    parser.add_argument("--models", type=Path, default=OUTPUT / "models")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    name = args.name
    width, height, fps, length, original, risk = inputs(args.cache, name)
    if not 1 <= args.frames <= length:
        parser.error("Choose a nonempty prefix within the video")
    zoom, other, _ = read_features(args.visual, name, length, fps, len(original))
    fold, _ = model_for(name, json.loads((RESULTS / "risk_models.json").read_bytes()))
    online = Online(width, height, fps, args.models, scored=group(name) == "frcnn", fold=fold)
    path = source(args.data, group(name)) / name / "det/det.txt"
    timings = []
    offset = total = 0
    for t, det in enumerate(load_frames(path, length), 1):
        image = cv2.imread(str(args.images / name / "img1" / f"{t:06d}.jpg"))
        start = perf_counter_ns()
        rows, p, chosen, z, o, _ = online.update(image, det)
        timings.append((perf_counter_ns() - start) / 1e6)
        end = offset + len(rows)
        for values, expected in ((rows, original), (p, risk), (z, zoom), (o, other)):
            np.testing.assert_allclose(values, expected[offset:end], rtol=0, atol=1e-12, equal_nan=True)
        total += len(chosen)
        offset = end
        if t == args.frames:
            break
    if offset != np.searchsorted(original[:, 0], args.frames, side="right"):
        raise ValueError("Missing confirmed observations")
    print(json.dumps(dict(name=name, frames=len(timings), rows=offset, queried=total,
                          p50_ms=float(np.median(timings)), p99_ms=float(np.percentile(timings, 99)))))


if __name__ == "__main__":
    main()
