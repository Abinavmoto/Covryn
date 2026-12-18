"""Optional post-score comparison of Supervision alerts with the fixed field reference."""

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path

import numpy as np

from .events import _crossings, _match

HERE = Path(__file__).parent
VERSION = "0.34.1"
SOURCE_SHA256 = "d7e819d7b0481a843e33fa7562915bbbafb62036bc887427015b89a16376ca5b"
METHODS = ("merged", "combined", "ocsort")


def upstream():
    import supervision as sv
    from supervision.detection.zones import line_zone

    if sv.__version__ != VERSION or sha256(Path(line_zone.__file__).read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("Install the pinned Supervision wheel in the optional benchmark environment")
    return sv


def alerts(sv, rows, spec):
    """Replay each report once. Every event gets the trigger frame's time and centre y."""
    width, height, fps, count = (spec[k] for k in ("width", "height", "fps", "frames"))
    start, end = sv.Point(width / 2, 0), sv.Point(width / 2, height)
    zones = {}
    for key, options in (("corners", {}), ("center", dict(triggering_anchors=(sv.Position.CENTER,)))):
        for k in (1, 2, 3):
            zones[f"{key}_{k}"] = sv.LineZone(start, end, minimum_crossing_threshold=k, **options)
    events = {key: [] for key in zones}
    if np.any(np.diff(rows[:, 0]) < 0):
        raise ValueError("Unordered MOT stream")
    batches = np.split(rows, np.searchsorted(rows[:, 0], np.arange(2, count + 1)))
    for frame, batch in enumerate(batches, 1):
        if np.any(batch[:, 0] != frame):
            raise ValueError("Unexpected MOT frame")
        boxes = batch[:, 2:6].copy()
        boxes[:, :2] -= 1
        boxes[:, 2:] += boxes[:, :2]
        det = sv.Detections(xyxy=boxes, tracker_id=batch[:, 1].astype(np.int64))
        for key, zone in zones.items():
            # A top-to-bottom line makes 'in' left to right. Empty frames age the ID state.
            for direction, mask in zip((1, -1), zone.trigger(det), strict=True):
                for i in np.flatnonzero(mask):
                    y = (boxes[i, 1] + boxes[i, 3]) / (2 * height)
                    events[key].append((direction, (frame - 1) / fps, y))
    result = {}
    for key, stream in events.items():
        if len(stream) != zones[key].in_count + zones[key].out_count:
            raise ValueError("Alerts and zone totals differ")
        result[key] = np.array(stream, dtype=float).reshape(-1, 3)
    return result


def field_alerts(path, rows, prior, width, height, fps):
    """Place each existing event at its second observation without changing the count."""
    from .diagnose import endpoints

    points = {(t, k): (y - 1 + h / 2) / height for t, k, _, y, _, h in rows[:, :6]}
    pairs = endpoints(path, width, fps, False)
    result = []
    for (direction, _, _), (_, end) in zip(prior, pairs, strict=True):
        result.append((direction, (end[0] - 1) / fps, points[end]))
    return np.array(result, dtype=float).reshape(-1, 3)


def check(path, expected):
    if sha256(path.read_bytes()).hexdigest() != expected:
        raise ValueError(f"Different file: {path}")


def compare(root, target):
    sv = upstream()
    specs = json.loads((HERE / "holdout.json").read_bytes())["sequences"]
    frozen = json.loads((HERE / "frozen.json").read_bytes())
    if sha256(json.dumps(specs, sort_keys=True).encode()).hexdigest() != frozen["specs"]:
        raise ValueError("Different sequence specifications")
    original = json.loads((HERE / "results/holdout.json").read_bytes())["events"]
    results = {}
    for name, spec in specs.items():
        args = spec["width"], spec["height"], spec["fps"]
        gt = root / name / "gt/gt.txt"
        check(gt, spec["labels_sha256"])
        truth = _crossings(gt, *args, labels=True)
        for method in METHODS:
            path = target / method / "data" / (name + ".txt")
            check(path, frozen["sequences"][name]["outputs"][method])
            prior = _crossings(path, *args)
            rows = np.loadtxt(path, delimiter=",", ndmin=2)
            issued = field_alerts(path, rows, prior, *args)
            if not np.array_equal(prior[:, 0], issued[:, 0]) or np.any(prior[:, 1] > issued[:, 1]):
                raise ValueError("Timing control changed events or backdated an alert")
            streams = dict(field_interpolated=prior, field_alert=issued, **alerts(sv, rows, spec))
            scores = {k: _match(truth, stream) for k, stream in streams.items()}
            if scores["field_interpolated"] != original[method][name]:
                raise ValueError("Changed reference events or scoring")
            results.setdefault(method, {})[name] = scores
    for clips in results.values():
        totals = {}
        for clip in clips.values():
            for key, counts in clip.items():
                totals.setdefault(key, Counter()).update(counts)
        clips["COMBINED_SEQ"] = totals
    return dict(post_hoc=True, supervision=VERSION, line_zone_sha256=SOURCE_SHA256, scores=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("data/dance/val"))
    parser.add_argument("--target", type=Path, default=Path("benchmark-output/field/holdout"))
    args = parser.parse_args()
    print(json.dumps(compare(args.root, args.target), indent=2, allow_nan=False))
