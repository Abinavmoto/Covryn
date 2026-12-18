"""Deterministic, detector-free ID continuity check. See occlusion.md."""

from collections import defaultdict
from itertools import count, pairwise
import json

from examples.connectors.replay import SIZE, make_tracker, track
from examples.multi_object_tracking import _iou

FPS = 10
IOU = 0.50


def walk(missing):
    for frame in range(36):
        yield [] if frame in missing else [("A", 60 + 5 * frame)]


def crossing():
    for frame in range(20):
        # Approach slowly, then pass each other between samples 9 and 10.
        x = 180 + 2 * frame if frame < 10 else 216 + 4 * (frame - 10)
        yield [("A", x), ("B", SIZE - x)]


def previous_frame(boxes, previous, ids, fresh):
    pairs = [(-_iou(box, old), i, j) for i, box in enumerate(boxes)
             for j, old in enumerate(previous)]
    matched, used = {}, set()
    for cost, i, j in sorted(pairs):
        if -cost < IOU:
            break
        if i not in matched and j not in used:
            matched[i] = ids[j]
            used.add(j)
    return [matched[i] if i in matched else next(fresh) for i in range(len(boxes))]


def metrics(history):
    switches, returns = [], []
    for label, seen in history.items():
        for (frame, old), (current, new) in pairwise(seen):
            if old != new:
                switches.append(dict(target=label, frame=current))
            if current > frame + 1:
                delay = next((t - current for t, identity in seen if t >= current and identity == old), None)
                returns.append(dict(target=label, missing_frames=current - frame - 1,
                                    return_frame=current, same_id_delay_frames=delay))
    return dict(matched=sum(map(len, history.values())), id_switches=len(switches),
                switches=switches, returns=returns)


def evaluate(frames, targets):
    tracker, fresh = make_tracker(), count(1)
    previous, ids = [], []
    histories = {name: defaultdict(list) for name in ("previous_frame_iou", "covryn")}
    detections = 0
    for frame, visible in enumerate(frames):
        # Order detections by image position. Never pass the labels to either method.
        visible = sorted(visible, key=lambda item: item[1])
        boxes = [[x - 20, 120, x + 20, 200] for _, x in visible]
        detections += len(boxes)
        ids = previous_frame(boxes, previous, ids, fresh)
        previous = boxes
        rows = [dict(bbox=box, confidence=0.9, class_id=0) for box in boxes]
        _, links = track(tracker, frame / FPS, rows, SIZE, SIZE)
        assigned = {a.detection_index: a.track_id for a in links}
        if set(assigned) != set(range(len(rows))) or len(set(assigned.values())) != len(rows):
            raise RuntimeError(f"Expected a distinct ID for each detection at frame {frame}")
        for index, (label, _) in enumerate(visible):
            histories["previous_frame_iou"][label].append((frame, ids[index]))
            histories["covryn"][label].append((frame, assigned[index]))
    return dict(frames=frame + 1, reference_boxes=targets * (frame + 1), detections=detections,
                **{name: metrics(h) for name, h in histories.items()})


def report():
    return dict(fps=FPS, iou_threshold=IOU,
                short_gaps=evaluate(walk(set(range(8, 11)) | set(range(18, 26))), 1),
                expired=evaluate(walk(range(8, 24)), 1),
                crossing=evaluate(crossing(), 2))


if __name__ == "__main__":
    print(json.dumps(report(), indent=2))
