"""Run python replay.py [output.json] with Covryn installed. Uses no videos or network."""

import argparse
from itertools import count
import json
from pathlib import Path

from covryn import MultiObjectTracker, TwoStageConfig

FPS, SIZE, WIDTH, HEIGHT, Y, IOU = 10, 416, 40, 80, 160, 0.5

# Reference values from benchmarks/detection/occlusion.json.
# Each switch list contains one frame index per affected target.
EXPECTED = {
    "short_gaps": (36, 25, {"covryn": [], "iou": [11, 26]}),
    "expired": (36, 20, {"covryn": [24], "iou": [24]}),
    "crossing": (20, 40, {"covryn": [10, 10], "iou": [10, 10]}),
}


def make_tracker():
    return MultiObjectTracker(
        max_tracks=256, max_detections=256, min_hits=2, max_age_s=0.5,
        measurement_variance=100.0, initial_velocity_variance=40_000.0,
        acceleration_spectral_density=900.0, size_spectral_density=100.0,
        max_mahalanobis_squared=25.0, association_metric="mahalanobis",
        two_stage=TwoStageConfig(
            low_confidence_threshold=0.10, high_confidence_threshold=0.35,
            new_track_threshold=0.35, max_lost_age_s=1.5, min_reactivation_iou=0.15,
        ),
    )


def walk(missing):
    for n in range(36):
        yield [] if n in missing else [("A", 60 + 5 * n)]


def crossing():
    for n in range(20):
        x = 180 + 2 * n if n < 10 else 216 + 4 * (n - 10)
        yield [("A", x), ("B", SIZE - x)]


def greedy(xs, old_xs, old_ids, fresh):
    # All boxes have identical dimensions and vertical position.
    pairs = []
    for i, x in enumerate(xs):
        for j, old_x in enumerate(old_xs):
            overlap = max(0, WIDTH - abs(x - old_x))
            ratio = overlap / (2 * WIDTH - overlap)
            if ratio >= IOU:
                pairs.append((-ratio, i, j))
    links, used = {}, set()
    for _, i, j in sorted(pairs):
        if i not in links and j not in used:
            links[i] = old_ids[j]
            used.add(j)
    return [links[i] if i in links else next(fresh) for i in range(len(xs))]


def replay(scene, frames):
    tracker, fresh = make_tracker(), count(1)
    old_xs, old_ids, last, trace = [], [], {}, []
    changes = {"covryn": [], "iou": []}
    for n, targets in enumerate(frames):
        # Sort by position. Only the scorer sees the target names.
        targets = sorted(targets, key=lambda row: row[1])
        xs = [x for _, x in targets]
        boxes = [[x - WIDTH / 2, Y - HEIGHT / 2, x + WIDTH / 2, Y + HEIGHT / 2] for x in xs]
        tracker.update(n / FPS, boxes, scores=[0.9] * len(xs), class_ids=[0] * len(xs))
        assigned = {a.detection_index: a.track_id for a in tracker.associations()}
        if set(assigned) != set(range(len(xs))) or len(set(assigned.values())) != len(xs):
            raise RuntimeError(f"{scene} frame {n} expected one distinct Covryn ID per box")
        old_ids = greedy(xs, old_xs, old_ids, fresh)
        old_xs = xs
        detections = []
        for i, (gt, x) in enumerate(targets):
            detection = dict(x=x, gt=gt, covryn=assigned[i], iou=old_ids[i])
            for method in changes:
                if gt in last and last[gt][method] != detection[method]:
                    changes[method].append(n)
            last[gt] = detection
            detections.append(detection)
        trace.append(dict(frame=n, time_s=n / FPS, detections=detections,
                          switches={k: len(v) for k, v in changes.items()}))

    actual = len(trace), sum(len(f["detections"]) for f in trace), changes
    if actual != EXPECTED[scene]:
        raise RuntimeError(f"{scene} expected {EXPECTED[scene]}, measured {actual}")
    return trace


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path, default=Path(__file__).with_name("traces.json"))
    args = parser.parse_args()
    scenes = {
        "short_gaps": replay("short_gaps", walk(set(range(8, 11)) | set(range(18, 26)))),
        "expired": replay("expired", walk(range(8, 24))),
        "crossing": replay("crossing", crossing()),
    }
    result = dict(fps=FPS, width=SIZE, height=SIZE, box_width=WIDTH, box_height=HEIGHT,
                  center_y=Y, iou_threshold=IOU, scenes=scenes)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Verified all three scenes and wrote {args.output}")


if __name__ == "__main__":
    main()
