"""Measure 120 frames of OpenCV vtest.avi on one CPU worker, excluding file I/O."""

import argparse
import hashlib
import json
from pathlib import Path
import platform
from time import perf_counter_ns

import cv2
import numpy as np
import onnxruntime as ort

from examples.connectors.nanodet import (
    MODEL_SHA256, NanoDet, STAGES, TRACKER, make_tracker, track,
)
from examples.connectors.yolox import YOLOX_SHA, YoloXNano

VIDEO_URL = "https://raw.githubusercontent.com/opencv/opencv/master/samples/data/vtest.avi"
VIDEO_SHA256 = "45cddc9490be69345cbdab64ca583be65987e864ca408038e648db99e10516cf"


def run(model, video, name):
    if hashlib.sha256(video.read_bytes()).hexdigest() != VIDEO_SHA256:
        raise ValueError("Expected the pinned OpenCV vtest.avi")
    cv2.setNumThreads(1)
    loading = perf_counter_ns()
    detector = YoloXNano(model) if name == "yolox" else NanoDet(model, threads=1)
    tracker = make_tracker()
    initialization_ms = (perf_counter_ns() - loading) / 1e6
    cap = cv2.VideoCapture(str(video))
    measurements = {"detect_ms": [], "track_ms": [], "combined_ms": []}
    detections = associations = frames_with_id = confirmed_frames = 0
    ids, confirmed = set(), set()
    raw = {"detections": [], "detections_with_id": [], "confirmed_observations": []}
    stats = {"capacity_drops": 0}
    previous = -1
    try:
        for i in range(120):
            ok, image = cap.read()
            ts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if not ok or not np.isfinite(ts) or ts <= previous:
                raise RuntimeError(f"Bad frame or timestamp at index {i}")
            previous = ts
            h, w = image.shape[:2]
            if i == 0:
                warm = make_tracker()
                for j in range(5):
                    track(warm, j / 10, detector.detect(image), w, h)
            start = perf_counter_ns()
            boxes = detector.detect(image, stats=stats)
            mid = perf_counter_ns()
            tracks, links = track(tracker, ts, boxes, w, h)
            end = perf_counter_ns()
            measurements["detect_ms"].append((mid - start) / 1e6)
            measurements["track_ms"].append((end - mid) / 1e6)
            measurements["combined_ms"].append((end - start) / 1e6)
            detections += len(boxes)
            associations += len(links)
            ids.update(link.track_id for link in links)
            frames_with_id += bool(links)
            active = {t.id for t in tracks if t.confirmed and t.observed}
            confirmed.update(active)
            confirmed_frames += bool(active)
            raw["detections"].append(len(boxes))
            raw["detections_with_id"].append(len(links))
            raw["confirmed_observations"].append(len(active))
    finally:
        cap.release()
    timings = {
        key: {f"p{p}": round(float(np.percentile(values, p)), 6) for p in (50, 95)}
        for key, values in measurements.items()
    }
    return dict(
        source=VIDEO_URL, video_sha256=VIDEO_SHA256, detector=name,
        model_sha256=YOLOX_SHA if name == "yolox" else MODEL_SHA256,
        frames=120, frame_size=[w, h], last_timestamp_s=previous,
        runtime=dict(python=platform.python_version(), platform=platform.platform(),
                     opencv=cv2.__version__, numpy=np.__version__, onnxruntime=ort.__version__,
                     threads=1, provider="CPUExecutionProvider"),
        tracker=TRACKER, two_stage=STAGES, nms_iou=0.60, detector_floor=0.10,
        methodology=(
            "First 120 source frames after five warmups on frame zero with a separate tracker. "
            "Detect includes resize, inference, decode and NMS. Track includes scaling, "
            "update and associations. Excludes file I/O, video decoding and rendering. "
            "ID coverage includes births. No ground truth or accuracy measurement."
        ),
        initialization_ms=initialization_ms, latency=timings,
        combined_frames_per_second=round(120000 / sum(measurements["combined_ms"]), 2),
        capacity_drops=stats["capacity_drops"],
        detections=detections, detections_with_id=associations,
        detection_id_coverage=round(associations / detections, 5) if detections else None,
        distinct_ids=len(ids), distinct_confirmed_ids=len(confirmed),
        frames_with_id=frames_with_id, frames_with_confirmed_observation=confirmed_frames,
        per_frame={**raw, **measurements},
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--detector", choices=("nanodet", "yolox"), default="nanodet")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = run(args.model, args.video, args.detector)
    default = "video_yolox.json" if args.detector == "yolox" else "video.json"
    output = args.output or Path(__file__).with_name(default)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
