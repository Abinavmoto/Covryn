"""Trace one image-line crossing in an apple grading video, using Covryn 0.1.0.

Source: Apple grading and packing, Amanpanta1990, CC BY-SA 4.0.
https://commons.wikimedia.org/wiki/File:Apple_grading_and_packing.webm
https://creativecommons.org/licenses/by-sa/4.0/
The crop and front-row filter were chosen for demonstration. The camera moves.
Circles can miss fruit or include background. This is not a yield measurement.
"""

import argparse
from hashlib import sha256
import json
from pathlib import Path

import cv2 as cv
import numpy as np

from covryn.count import DirectionalCounter
from covryn.replay import SCHEMA, Session


SOURCE_SHA256 = "bf2881e21b9d3ea2ae980d71d7d5e85a9d25eac606252ea1fa1f2524527c2307"
FIRST, STOP, FPS = 330, 390, 60


def detect(crop):
    """Find round shapes in the foreground using only this frame."""
    red = cv.GaussianBlur(crop[:, :, 2], (5, 5), 1)
    circles = cv.HoughCircles(
        red, cv.HOUGH_GRADIENT, dp=1, minDist=28, param1=70,
        param2=21, minRadius=13, maxRadius=24,
    )
    if circles is None:
        return []
    boxes = []
    height, width = crop.shape[:2]
    for x, y, radius in np.rint(circles[0]).astype(int).tolist():
        if y < 96:  # Keep the near row of the grading machine.
            continue
        if x < radius or y < radius or x + radius > width or y + radius > height:
            continue
        # Each accepted circle receives the same score. No probability calibration.
        boxes.append({
            "bbox": [x - radius, y - radius, x + radius, y + radius],
            "confidence": 1.0,
            "class_id": 0,
        })
    return sorted(boxes, key=lambda row: row["bbox"])


def frames(source):
    if sha256(source.read_bytes()).hexdigest() != SOURCE_SHA256:
        raise ValueError("Expected the original Apple_grading_and_packing.webm")
    video = cv.VideoCapture(str(source))
    try:
        for index in range(STOP):
            ok, frame = video.read()
            if not ok:
                raise ValueError(f"Cannot decode source frame {index}")
            if index < FIRST:
                continue
            crop = frame[205:405, 440:840]
            yield {
                "schema_version": SCHEMA,
                "stream_id": "grading",
                "session_id": "v1",
                "frame_id": index - FIRST,
                "timestamp_s": index / FPS,  # Nominal time from source frame zero.
                "frame_size": [crop.shape[1], crop.shape[0]],
                "detections": detect(crop),
            }
    finally:
        video.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path, help="Folder for three JSONL files")
    args = parser.parse_args()
    cv.setNumThreads(1)
    cv.ocl.setUseOpenCL(False)
    session = Session()
    counter = DirectionalCounter()
    args.output.mkdir(parents=True, exist_ok=True)
    with (
        (args.output / "detections.jsonl").open("w", encoding="utf-8") as detections,
        (args.output / "tracks.jsonl").open("w", encoding="utf-8") as tracks,
        (args.output / "events.jsonl").open("w", encoding="utf-8") as events,
    ):
        for record in frames(args.source):
            print(json.dumps(record, allow_nan=False), file=detections)
            print(json.dumps(session.update(record), allow_nan=False), file=tracks)
            for event in counter.update(record):
                print(json.dumps(event, allow_nan=False), file=events)
    print(json.dumps(counter.totals))


if __name__ == "__main__":
    main()
