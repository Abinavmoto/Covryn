"""Count confirmed line crossings in one DetectionFrame v1 stream."""

from __future__ import annotations

import argparse
from copy import deepcopy
from hashlib import sha256
import json
import math
from pathlib import Path
import sys

from ._frames import read_records
from .replay import SCHEMA, Session, _add_video_option, _video_options


class DirectionalCounter:
    """Track by source time. Count each local ID at most once per direction."""

    def __init__(self, *, line_x=0.5, band=0.01, max_event_gap_s=0.5, class_id=None,
                 video_fps=None, unscored=False, observation_recovery=False, dense=False,
                 shared_motion=False):
        if not 0 < line_x < 1 or not 0 <= band < min(line_x, 1 - line_x):
            raise ValueError("Line and band edges must lie strictly inside the frame")
        if not math.isfinite(max_event_gap_s) or max_event_gap_s <= 0:
            raise ValueError("max_event_gap_s must be finite and positive")
        if class_id is not None and (type(class_id) is not int or not 0 <= class_id < 2**32):
            raise ValueError("class_id must be an unsigned 32-bit integer")
        self.session = Session(video_fps=video_fps, unscored=unscored,
                               observation_recovery=observation_recovery, dense=dense,
                               shared_motion=shared_motion)
        self.rule = dict(line_x=line_x, band=band, max_event_gap_s=max_event_gap_s,
                         class_id=class_id, **self.session.provenance)
        self.previous = {}
        self.counted = set()
        self.totals = {"left_to_right": 0, "right_to_left": 0}

    def update(self, record):
        result = self.session.update(record)
        now = result["timestamp_s"]
        width, _ = result["frame_size"]
        line = self.rule["line_x"] * width
        band = self.rule["band"] * width
        active = {track["id"] for track in result["tracks"]}
        retained = active | {track.id for track in self.session.tracker.lost_tracks()}
        # Keep deduplication across reactivation, but bound memory by tracker capacity.
        self.counted = {key for key in self.counted if key[0] in retained}
        self.previous = {
            key: point for key, point in self.previous.items()
            # Allow one rounding step at the inclusive boundary (e.g. 0.1 + 0.7).
            if key in retained and now <= math.nextafter(
                point["timestamp_s"] + self.rule["max_event_gap_s"], math.inf
            )
        }
        observed = {t["id"] for t in result["tracks"] if t["confirmed"] and t["observed"]}
        events = []
        for link in result["associations"]:
            identity = link["track_id"]
            row = record["detections"][link["detection_index"]]
            if identity not in observed:
                continue
            if self.rule["class_id"] is not None and row["class_id"] != self.rule["class_id"]:
                continue
            left, top, right, bottom = row["bbox"]
            x = (left + right) / 2
            if line - band <= x <= line + band:
                continue
            point = dict(frame_id=result["frame_id"], timestamp_s=now,
                         detection_index=link["detection_index"], stage=link["stage"],
                         class_id=row["class_id"], center_px=[x, (top + bottom) / 2])
            prior = self.previous.get(identity)
            self.previous[identity] = point
            if prior is None or (prior["center_px"][0] < line) == (x < line):
                continue
            direction = "left_to_right" if x > line else "right_to_left"
            key = (identity, direction)
            if key in self.counted:
                continue
            self.counted.add(key)
            self.totals[direction] += 1
            event = dict(
                schema_version="covryn.directional-crossing.v1", rule=self.rule.copy(),
                stream_id=result["stream_id"], session_id=result["session_id"],
                track_id=identity, direction=direction, frame_size=list(result["frame_size"]),
                inferred_interval_s=[prior["timestamp_s"], now], start=deepcopy(prior), end=deepcopy(point),
            )
            encoded = json.dumps(event, sort_keys=True, separators=(",", ":"), allow_nan=False)
            event["event_id"] = sha256(encoded.encode()).hexdigest()
            events.append(event)
        return events


def demo():
    """One synthetic cup moves right across the midline, pauses and returns."""
    for i, x in enumerate([180, 188, 196, 204, 212, 220, 224, 224, 220, 212, 204, 196, 188]):
        yield dict(
            schema_version=SCHEMA, stream_id="synthetic-cup", session_id="round-trip-v1",
            frame_id=i, timestamp_s=i / 10, frame_size=[416, 256],
            detections=[dict(bbox=[x - 12, 90, x + 12, 130], confidence=0.9, class_id=41)],
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("input", type=Path, nargs="?", help="One detection JSONL file")
    mode.add_argument("--demo", action="store_true", help="Run a synthetic round trip")
    parser.add_argument("--line-x", type=float, default=0.5, help="Fraction of image width")
    parser.add_argument("--band", type=float, default=0.01, help="Half-width as a width fraction")
    parser.add_argument("--max-event-gap-s", type=float, default=0.5)
    parser.add_argument("--class-id", type=int, help="Only count detections with this class")
    _add_video_option(parser)
    args = parser.parse_args(argv)
    frames = 0
    try:
        counter = DirectionalCounter(line_x=args.line_x, band=args.band,
                                     max_event_gap_s=args.max_event_gap_s, class_id=args.class_id,
                                     **_video_options(args))
        for row in demo() if args.demo else read_records(args.input):
            for event in counter.update(row):
                print(json.dumps(event, allow_nan=False))
            frames += 1
        if not frames:
            raise ValueError("Empty detection stream")
    except (ValueError, OSError, OverflowError, RuntimeError) as exc:
        parser.error(f"Stopped after {frames} complete frames. Discard partial output. {exc}")
    print(json.dumps(dict(frames=frames, counts=counter.totals, rule=counter.rule)), file=sys.stderr)


if __name__ == "__main__":
    main()
