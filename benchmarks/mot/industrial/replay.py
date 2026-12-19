"""Run trackers on ordered detections without reading labels. Freeze all outputs."""

from collections import Counter
from io import StringIO
import json
from pathlib import Path

import numpy as np
from covryn import MultiObjectTracker

from ..baselines import build_tracker
from ..run import file_hash, write_frame
from ..trials.streams import frames
from .boost import Boost
from .extract import OUT
from .trust import Trust

HERE = Path(__file__).parent
TRUCKS = ("earth104154", "earth152129", "earth134516")
PRIMARY = (*TRUCKS, "bag")
SOURCES = {name: (name, 7, 480, 272, 30, 3000) for name in TRUCKS}
SOURCES.update(bag=("conveyor", 28, 1920, 1080, 60, 1147),
               man=("conveyor", 0, 1920, 1080, 60, 1582))
BASELINES = ("ocsort", "bytetrack")
METHODS = (*BASELINES, "covryn", "boost", "trust", "combined", "broad", "strict")


def stream(method, width, height, fps, stats):
    """Advance on every timestamp, including frames with no detections."""
    if method in BASELINES:
        return build_tracker(method, fps, width, height)
    if method not in METHODS:
        raise ValueError(method)
    tracker = MultiObjectTracker.for_video(width=width, height=height, fps=fps,
                                          shared_motion=True, dense=False, unscored=False)
    boost = Boost(gap_only=method != "broad") if method in ("boost", "combined", "broad") else None
    trust = Trust(crowded_only=method != "strict") if method in ("trust", "combined", "strict") else None
    previous = []
    tick = 0

    def update(det):
        nonlocal previous, tick
        scores = det[:, 4] if boost is None else boost.update(det, previous)
        tracks = tracker.update(tick / fps, det[:, :4].tolist(), scores=scores.tolist(),
                                class_ids=[1] * len(det))
        tick += 1
        links = {a.track_id: a.detection_index for a in tracker.associations()}
        if boost is not None:
            stats["promoted"] += len(boost.targets)
            stats["wrong_target"] += sum(links.get(k) != i for i, k in boost.targets.items())
            previous = [dict(id=r.id, box=r.bbox, confirmed=r.confirmed, observed=r.observed)
                        for r in tracks]
        # Always use the original detector score for output admission.
        rows = np.asarray([(r.id, *r.bbox, det[links[r.id], 4], round(r.age_s * fps) + 1)
                           for r in tracks if r.observed and r.confirmed], float).reshape(-1, 7)
        if trust is not None:
            keep = trust.update(rows)
            stats["withheld"] += int((~keep).sum())
            rows = rows[keep]
        return rows[:, [1, 2, 3, 4, 0]]

    return update


def run(method, data, width, height, fps, length):
    stats = Counter()
    update = stream(method, width, height, fps, stats)
    result = StringIO()
    for tick, batch in enumerate(frames(data, length), start=1):
        rows = update(batch[:, 1:])
        write_frame(result, tick, rows)
        stats["reported"] += len(rows)
    return result.getvalue().encode("ascii"), dict(stats)


def replay(out=OUT):
    manifest = {}
    for name, (source, category, width, height, fps, length) in SOURCES.items():
        path = out / (source + ".npy")
        raw = np.load(path, allow_pickle=False)
        if not np.isfinite(raw).all() or (np.diff(raw[:, 0]) < 0).any():
            raise ValueError("Invalid detection stream")
        data = raw[(raw[:, 0] <= length) & (raw[:, 1] == category)][:, [0, 2, 3, 4, 5, 6]]
        data.setflags(write=False)
        results = {}
        for method in METHODS:
            full, stats = run(method, data, width, height, fps, length)
            prefix, _ = run(method, data[data[:, 0] <= 120], width, height, fps, 120)
            expected = b"".join(r for r in full.splitlines(True) if int(r.split(b",")[0]) <= 120)
            if prefix != expected:
                raise ValueError(f"{method} changed earlier results on {name}")
            target = out / method / "data" / (name + ".txt")
            target.parent.mkdir(exist_ok=True, parents=True)
            target.write_bytes(full)
            results[method] = dict(sha256=file_hash(target), **stats)
        manifest[name] = dict(source=list(SOURCES[name]), detections=len(data),
                              sha256=file_hash(path), prefix_frames=120, methods=results)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    replay()
