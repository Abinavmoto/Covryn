"""Compare motion alone with RGB-assisted tracking on unlabeled OpenCV video.

From the repository root, after acquiring the inputs as in benchmarks/detection:
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -m benchmarks.detection.appearance_video \
    --video data/vtest.avi --model data/yolox_nano.onnx
"""
import argparse
from hashlib import sha256
from inspect import signature
import json
from pathlib import Path
import platform
from time import perf_counter_ns

import cv2
import numpy as np
import onnxruntime as ort

from benchmarks.detection.video import VIDEO_SHA256
from examples.connectors.appearance import sample_colors
from examples.connectors.count import DirectionalCounter
from examples.connectors.replay import make_tracker, track, SCHEMA
from examples.connectors.yolox import YOLOX_SHA, YoloXNano


def inputs(video, model):
    if sha256(video.read_bytes()).hexdigest() != VIDEO_SHA256:
        raise ValueError("Expected OpenCV vtest.avi")
    if "appearance_rgb" not in signature(make_tracker().update).parameters:
        raise RuntimeError("Rebuild the tracking wheel with RGB support")
    cv2.setNumThreads(1)
    detector = YoloXNano(model)
    source = cv2.VideoCapture(str(video))
    try:
        for i in range(120):
            ok, image = source.read()
            ts = source.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not ok or not np.isclose(ts, i / 10):
                raise RuntimeError(f"Unexpected frame or time at {i}")
            yield ts, image, detector.detect(image)
    finally:
        source.release()


def run(frames, use_rgb, collect):
    tracker = make_tracker()
    counter = DirectionalCounter()
    links, events, ms, colored = {}, [], [], 0
    for i, (ts, image, detections) in enumerate(frames):
        h, w = image.shape[:2]
        rows = [d.copy() for d in detections]
        start = perf_counter_ns()
        if use_rgb:
            for row, rgb in zip(rows, sample_colors(image, rows)):
                row["appearance_rgb"] = rgb
        _, assigned = track(tracker, ts, rows, w, h)
        ms.append((perf_counter_ns() - start) / 1e6)
        if collect:
            colored += sum(r.get("appearance_rgb") is not None for r in rows)
            links.update({(i, a.detection_index): a.track_id for a in assigned})
            events.extend(counter.update(dict(
                schema_version=SCHEMA, stream_id="opencv", session_id="vtest",
                frame_id=i, timestamp_s=ts, frame_size=[w, h], detections=rows,
            )))
    return ms, links, events, dict(assigned=len(links), rgb_samples=colored,
                                   distinct_ids=len(set(links.values())), counts=counter.totals)


def predecessors(links):
    # Compare the previous detection in each trajectory, ignoring ID numbering.
    last, result = {}, {}
    for key, identity in sorted(links.items()):
        result[key] = last.get(identity)
        last[identity] = key
    return result


def crossings(events):
    return [[e["direction"], e["start"]["frame_id"], e["start"]["detection_index"],
             e["end"]["frame_id"], e["end"]["detection_index"]] for e in events]


def compare(video, model):
    frames = list(inputs(video, model))
    times = {False: [], True: []}
    outputs = {}
    for rgb in times:
        _, links, events, summary = run(frames, rgb, True)
        outputs[rgb] = links, events, summary
    for i in range(10):
        for rgb in ((False, True) if i % 2 == 0 else (True, False)):
            times[rgb].extend(run(frames, rgb, False)[0])
    a, b = [outputs[rgb][0] for rgb in times]
    left, right = predecessors(a), predecessors(b)
    changed = [k for k in a.keys() & b.keys() if left[k] != right[k]]
    equal_events = sorted(crossings(outputs[False][1])) == sorted(crossings(outputs[True][1]))
    report = dict(
        source_sha256=VIDEO_SHA256, model_sha256=YOLOX_SHA, frames=len(frames),
        detections=sum(len(x[2]) for x in frames), assigned_both=len(a.keys() & b.keys()),
        assigned_motion_only=len(a.keys() - b.keys()), assigned_rgb_only=len(b.keys() - a.keys()),
        changed_predecessors_for_shared_assignments=len(changed),
        changed_frames=sorted({k[0] for k in changed}),
        same_crossing_intervals_and_detections=equal_events,
        runtime=dict(python=platform.python_version(), numpy=np.__version__,
                     opencv=cv2.__version__, onnxruntime=ort.__version__),
        procedure="One untimed replay per mode. Ten timed passes per mode in alternating "
                  "order with fresh trackers. Milliseconds per frame, pooled. Excludes "
                  "detection, decoding, copying, counting, and serialization. No labels.",
    )
    for rgb, name in [(False, "motion"), (True, "rgb")]:
        report[name] = dict(**outputs[rgb][2], crossings=crossings(outputs[rgb][1]),
                            latency_ms={f"p{q}": round(float(np.percentile(times[rgb], q)), 6)
                                        for q in (50, 95)})
    diff = np.array(times[True]) - np.array(times[False])
    report["median_paired_delta_ms"] = round(float(np.median(diff)), 6)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--video", required=True, type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.video, args.model), indent=2, allow_nan=False))
