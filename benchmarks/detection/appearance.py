"""Synthetic crossing controls with identical boxes and sampled pixel colors.

Run `python -m benchmarks.detection.appearance` for switch counts. These scenes
test association only. Ground truth supplies boxes and scores the output.
"""

from collections import defaultdict
import json

import numpy as np

from benchmarks.detection.occlusion import FPS, crossing, metrics
from examples.connectors.appearance import sample_colors
from examples.connectors.replay import SIZE, make_tracker, track

SCENES = ("crossing", "reversal", "same_color", "missing", "changed_color")
COLORS = ([44, 102, 221], [250, 252, 255])


def render(scene, frame, positions):
    # A reversal keeps A on the left. The unlabeled boxes never change.
    if scene in ("reversal", "changed_color"):
        positions = sorted(positions)
    colors = COLORS
    if scene == "same_color":
        colors = (COLORS[0], COLORS[0])
    elif scene == "changed_color" and frame >= 10:
        # Adverse control: each reversing object takes on the other's color.
        colors = COLORS[::-1]
    image = np.empty((SIZE, SIZE, 3), dtype=np.uint8)
    image[:] = (245, 237, 234)  # BGR
    objects = []
    for label, x, rgb in zip(("A", "B"), positions, colors):
        image[120:200, x - 20:x + 20] = rgb[::-1]  # B occludes A.
        objects.append(dict(label=label, x=x, bbox=[x - 20, 120, x + 20, 200], rgb=rgb.copy()))
    return image, objects


def evaluate(scene="crossing", *, alternate=False):
    """Return per-frame ground truth, measured colors and both trackers' IDs."""
    if scene not in SCENES:
        raise ValueError(f"Unknown scene {scene!r}")
    trackers = {name: make_tracker() for name in ("motion", "appearance")}
    histories = {name: defaultdict(list) for name in trackers}
    frames = []
    for frame, visible in enumerate(crossing()):
        image, objects = render(scene, frame, [x for _, x in visible])
        order = sorted(objects, key=lambda o: o["x"], reverse=alternate and frame % 2 == 1)
        rows = [dict(bbox=o["bbox"], confidence=0.9, class_id=0) for o in order]
        samples = [None] * len(rows) if scene == "missing" else sample_colors(image, rows)
        enriched = []
        for obj, row, sample in zip(order, rows, samples, strict=True):
            obj["sample_rgb"] = sample
            enriched.append(row if sample is None else dict(row, appearance_rgb=sample))
        timestamp = frame / FPS
        for name, tracker in trackers.items():
            inputs = rows if name == "motion" else enriched
            _, links = track(tracker, timestamp, inputs, SIZE, SIZE)
            ids = {link.detection_index: link.track_id for link in links}
            if set(ids) != {0, 1} or len(set(ids.values())) != 2:
                raise RuntimeError(f"Expected two distinct assignments at frame {frame}")
            for i, obj in enumerate(order):
                obj[name + "_id"] = ids[i]
                histories[name][obj["label"]].append((frame, ids[i]))
        frames.append(dict(frame=frame, timestamp_s=timestamp, objects=objects))
    return dict(scene=scene, fps=FPS, frames=frames,
                **{name: metrics(history) for name, history in histories.items()})


def report():
    return {scene: {k: v for k, v in evaluate(scene).items() if k in ("motion", "appearance")}
            for scene in SCENES}


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
