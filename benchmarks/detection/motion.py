"""Exploratory MOT17-09 association check. See motion.md for conditions of use."""

import argparse
from collections import defaultdict
import csv
from hashlib import sha256
from itertools import count, pairwise
import json
from pathlib import Path
import platform

import cv2
import numpy as np
import onnxruntime as ort

from examples.connectors.replay import STAGES, TRACKER, make_tracker, track
from examples.connectors.yolox import YOLOX_SHA, YoloXNano

GT_SHA256 = "592f0d5b519c03b35bb1578c33d726460f63abb91ea0c515f87e8d6d76be001d"
SCORE = 0.35
IOU = 0.50
WIDTH, HEIGHT, FPS = 1920, 1080, 30


def iou(a, b):
    w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    area = sum((box[2] - box[0]) * (box[3] - box[1]) for box in (a, b))
    return w * h / (area - w * h)


def greedy(left, right):
    """Return a one-to-one left-index to right-index mapping, highest IoU first."""
    pairs = [(-iou(a, b), i, j) for i, a in enumerate(left) for j, b in enumerate(right)]
    matches, used = {}, set()
    for cost, i, j in sorted(pairs):
        if -cost < IOU:
            break
        if i not in matches and j not in used:
            matches[i] = j
            used.add(j)
    return matches


def labels(path):
    if sha256(path.read_bytes()).hexdigest() != GT_SHA256:
        raise ValueError("Expected the original MOT17-09-DPM training gt/gt.txt")
    people, distractors = defaultdict(dict), defaultdict(list)
    with path.open(newline="", encoding="utf-8") as stream:
        for row in csv.reader(stream):
            frame, identity, left, top, w, h, active, kind = map(int, row[:8])
            x, y = left - 1, top - 1
            box = (x, y, x + w, y + h)
            if active == 1 and kind == 1:
                people[frame][identity] = box
            elif kind in (2, 7, 8, 12):
                distractors[frame].append(box)
    return people, distractors


def summarize(histories):
    shared = defaultdict(set)
    for person, ids in histories.items():
        for identity in ids:
            shared[identity].add(person)
    return dict(
        switches=sum(a != b for ids in histories.values() for a, b in pairwise(ids)),
        people_with_multiple_ids=sum(len(set(ids)) > 1 for ids in histories.values()),
        ids_shared_by_people=sum(len(people) > 1 for people in shared.values()),
    )


def run(sequence, model, frames=range(1, 101)):
    people, distractors = labels(sequence / "gt/gt.txt")
    files = [sequence / f"img1/{n:06d}.jpg" for n in frames]
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(path)
    cv2.setNumThreads(1)
    detector, tracker = YoloXNano(model), make_tracker()
    previous, previous_ids, next_id = [], [], count(1)
    methods = {key: defaultdict(list) for key in ("previous_frame_iou", "covryn")}
    digest = sha256()
    total = raw = ignored = matched = 0
    for n, path in zip(frames, files):
        content = path.read_bytes()
        digest.update(content)
        image = cv2.imdecode(np.frombuffer(content, np.uint8), cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != (HEIGHT, WIDTH):
            raise ValueError(f"Bad frame {path}")
        rows = [d for d in detector.detect(image) if d["class_id"] == 0 and d["confidence"] >= SCORE]
        boxes = [d["bbox"] for d in rows]
        links = greedy(boxes, previous)
        baseline = [previous_ids[links[i]] if i in links else next(next_id) for i in range(len(rows))]
        previous, previous_ids = boxes, baseline

        _, associations = track(tracker, (n - 1) / FPS, rows, WIDTH, HEIGHT)
        covryn = {a.detection_index: a.track_id for a in associations}
        if set(covryn) != set(range(len(rows))) or len(set(covryn.values())) != len(rows):
            raise RuntimeError(f"Expected one distinct track ID per detection on frame {n}")

        # Use labels only for scoring, after both methods have assigned their IDs.
        truth = people[n]
        identities = list(truth)
        hits = greedy(boxes, list(truth.values()))
        unmatched = [box for i, box in enumerate(boxes) if i not in hits]
        ignored += len(greedy(unmatched, distractors[n]))
        total += len(truth)
        raw += len(rows)
        matched += len(hits)
        for i, j in hits.items():
            methods["previous_frame_iou"][identities[j]].append(baseline[i])
            methods["covryn"][identities[j]].append(covryn[i])

    return dict(
        scope="Exploratory association check on MOT17-09-DPM train",
        first_frame=frames[0], last_frame=frames[-1], frames=len(frames), fps=FPS,
        gt_sha256=GT_SHA256, concatenated_jpegs_sha256=digest.hexdigest(),
        model_sha256=YOLOX_SHA, score_threshold=SCORE, iou_threshold=IOU,
        python=platform.python_version(), opencv=cv2.__version__, numpy=np.__version__,
        onnxruntime=ort.__version__, tracker=TRACKER, two_stage=STAGES,
        ground_truth_boxes=total, people=len({p for n in frames for p in people[n]}),
        detections=raw, ignored_distractor_matches=ignored, matched=matched,
        unmatched_detections=raw - ignored - matched, missed=total - matched,
        people_matched=len(methods["covryn"]),
        association={name: summarize(history) for name, history in methods.items()},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence", type=Path, required=True)
    parser.add_argument("--yolox", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("benchmark-output/motion.json"))
    args = parser.parse_args()
    result = run(args.sequence, args.yolox)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
