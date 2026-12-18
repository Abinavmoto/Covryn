"""Run a CPU detector and Covryn locally. Save replayable detections and exact track links."""

from __future__ import annotations

import argparse
from contextlib import closing
from datetime import datetime, timezone
import hashlib
from importlib.metadata import version
import json
import math
from pathlib import Path
from time import monotonic
from uuid import uuid4

import cv2
import numpy as np

from .appearance import sample_colors
from .nanodet import CLASSES, MEAN, MODEL_SHA256, MODEL_URL, STD, NanoDet, download_model
from .replay import SCHEMA, SIZE, STAGES, TRACKER, Session
from .yolox import YOLOX_SHA, YOLOX_URL, YoloXNano


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def frames(args, info):
    """One synchronous frame in flight. Never manufacture an empty detection."""
    if args.image is not None:
        image = cv2.imread(str(args.image))
        if image is None:
            raise ValueError("Could not decode image")
        yield 0.0, image
        info["stop"] = "single_image"
        return
    live = args.webcam is not None
    cap = cv2.VideoCapture(args.webcam if live else str(args.video))
    try:
        if not cap.isOpened():
            raise ValueError("Could not open capture source")
        expected = None if live else cap.get(cv2.CAP_PROP_FRAME_COUNT)
        if live:
            info["buffer_size_one_accepted"] = cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        count = 0
        start = monotonic()
        while args.max_frames is None or count < args.max_frames:
            ok, frame = cap.read()
            elapsed = monotonic() - start
            if not ok:
                if live or not count or (expected > 0 and count < expected):
                    raise ValueError(f"Capture stopped unexpectedly after {count} frames")
                info["stop"] = "end_of_file" if expected > 0 else "end_or_decode_error"
                return
            if live:
                stamp = elapsed
            elif args.fps is not None:
                stamp = count / args.fps
            else:
                stamp = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000
            yield stamp, frame
            count += 1
        info["stop"] = "max_frames"
    finally:
        cap.release()


def annotate(image, detections, associations):
    """Draw only detections consumed by Covryn, including tentative births."""
    labels = []
    for link in associations:
        row = detections[link["detection_index"]]
        x1, y1, x2, y2 = map(round, row["bbox"])
        color = (72, 208, 255) if link["stage"] == "birth" else (166, 240, 74)
        label = f"#{link['track_id']} {CLASSES[row['class_id']]} {row['confidence']:.0%}"
        cv2.rectangle(image, (x1, y1), (x2, y2), color, 2, cv2.LINE_AA)
        width = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)[0][0] + 8
        x = max(0, min(x1, image.shape[1] - width))
        # Prefer above the object. Move below or to a nearby row in crowded scenes.
        candidates = [max(y1, 21), y2 + 21, y1 - 23, y1 + 23, y2 + 44]
        for y in candidates:
            if 21 <= y <= image.shape[0] and all(
                x + width <= left or x >= right or abs(y - bottom) >= 22
                for left, right, bottom, _, _ in labels
            ):
                labels.append((x, x + width, y, label, color))
                break
    for x, right, y, label, color in labels:
        cv2.rectangle(image, (x, y - 21), (right, y), color, -1)
        cv2.putText(image, label, (x + 4, y - 6), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (24, 28, 27), 1, cv2.LINE_AA)
    return image


def run(args):
    cv2.setNumThreads(1)
    yolo = args.detector == "yolox"
    url, digest = (YOLOX_URL, YOLOX_SHA) if yolo else (MODEL_URL, MODEL_SHA256)
    model = args.model or Path.home() / ".cache/covryn" / url.rsplit("/", 1)[-1]
    if args.download_model and not model.exists():
        download_model(model, url, digest)
    detector = YoloXNano(model) if yolo else NanoDet(model, args.backend)
    session = Session()
    source = args.image or args.video
    kind = "webcam" if source is None else "video" if args.video else "image"
    clock = {
        "webcam": "monotonic seconds at read completion since capture start",
        "video": f"frame_id / {args.fps}" if args.fps else "CAP_PROP_POS_MSEC / 1000",
        "image": "single frame at zero",
    }[kind]
    info = dict(
        stream_id=args.stream_id, session_id=uuid4().hex,
        started_utc=datetime.now(timezone.utc).isoformat(),
        source=source.name if source else args.webcam, kind=kind, clock=clock,
        source_sha256=sha256(source) if source else None, source_note=args.source_note,
        runtime=dict(opencv=cv2.__version__, numpy=np.__version__, covryn=version("filterpy-rust"),
                     onnxruntime=version("onnxruntime") if args.backend == "onnxruntime" else None),
        detector=args.detector, backend=args.backend, model=url, model_sha256=digest, classes=CLASSES,
        preprocessing=(
            dict(size=SIZE, color="BGR", resize="linear, floor, bottom/right padding 114")
            if yolo else dict(size=SIZE, color="RGB", resize="linear, floor, centered black padding",
                              mean=MEAN.tolist(), std=STD.tolist())
        ),
        score_floor=0.10, class_aware_nms_iou=0.60, tracker=TRACKER, two_stage=STAGES,
        tracker_scale="416 / max(width, height)", frames=0, deliberate_drops=0,
        max_processing_ms=0.0, capacity_drops=0, stop="interrupted",
    )
    if args.appearance:
        info["appearance"] = dict(field="appearance_rgb", method="median_rgb_9x9_v1",
                                  min_extent_px=10, min_visible=9, occluder_confidence=0.35)
    root = args.output_dir
    root.mkdir(parents=True, exist_ok=False)
    raw, results = root / "detections.jsonl", root / "tracks.jsonl"
    try:
        with (raw.open("w", encoding="utf-8") as detections,
              results.open("w", encoding="utf-8") as tracks,
              closing(frames(args, info)) as inputs):
            for i, (timestamp, image) in enumerate(inputs):
                started = monotonic()
                rows = detector.detect(image, stats=info)
                if args.appearance:
                    for row, rgb in zip(rows, sample_colors(image, rows)):
                        row["appearance_rgb"] = rgb
                record = dict(
                    schema_version=SCHEMA, stream_id=info["stream_id"],
                    session_id=info["session_id"], frame_id=i, timestamp_s=timestamp,
                    frame_size=list(image.shape[1::-1]), detections=rows,
                )
                result = session.update(record)
                if args.annotate:
                    output = annotate(image, rows, result["associations"])
                    if not cv2.imwrite(str(root / f"{i:06d}.jpg"), output):
                        raise OSError("Failed to write annotated frame")
                detections.write(json.dumps(record, allow_nan=False) + "\n")
                tracks.write(json.dumps(result, allow_nan=False) + "\n")
                info["frames"] += 1
                info["max_processing_ms"] = max(
                    info["max_processing_ms"], 1000 * (monotonic() - started),
                )
    except Exception as exc:
        info.update(stop="error", error=str(exc), failed_frame_id=info["frames"])
        raise
    finally:
        for path in (raw, results):
            if path.exists():
                info[path.stem + "_sha256"] = sha256(path)
        (root / "manifest.json").write_text(
            json.dumps(info, indent=2, allow_nan=False) + "\n", encoding="utf-8",
        )
    return info


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--image", type=Path)
    inputs.add_argument("--video", type=Path)
    inputs.add_argument("--webcam", type=int)
    parser.add_argument("--detector", choices=("nanodet", "yolox"), default="nanodet")
    parser.add_argument("--model", type=Path)
    parser.add_argument("--download-model", action="store_true",
                        help="fetch the pinned model if missing")
    parser.add_argument("--backend", choices=("onnxruntime", "opencv"), default="onnxruntime")
    parser.add_argument("--fps", type=float, help="override timestamps for verified CFR video")
    parser.add_argument("--max-frames", type=int, help="defaults to 300 for webcams")
    parser.add_argument("--stream-id", default="camera-01")
    parser.add_argument("--source-note", help="record origin, date and usage rights")
    parser.add_argument("--output-dir", type=Path, required=True, help="a new directory")
    parser.add_argument("--annotate", action="store_true", help="write JPEGs alongside JSONL")
    parser.add_argument("--appearance", action="store_true",
                        help="use and save median RGB cues for tracking visibly distinct objects")
    args = parser.parse_args(argv)
    if args.detector == "yolox" and args.backend != "onnxruntime":
        parser.error("YOLOX-Nano requires --backend onnxruntime")
    if args.fps is not None and (not args.video or not math.isfinite(args.fps) or args.fps <= 0):
        parser.error("--fps requires video and a finite positive rate")
    if args.webcam is not None and args.max_frames is None:
        args.max_frames = 300
    if args.max_frames is not None and args.max_frames <= 0:
        parser.error("--max-frames must be positive")
    if not args.stream_id.strip():
        parser.error("--stream-id must be nonempty")
    try:
        report = run(args)
    except (ValueError, OSError, ImportError, RuntimeError, cv2.error) as exc:
        parser.error(str(exc))
    print(f"{report['frames']} frames saved to {args.output_dir} ({report['stop']})")


if __name__ == "__main__":
    main()
