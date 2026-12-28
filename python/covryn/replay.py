"""Replay a single detector session using Covryn without OpenCV or a model."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path

from covryn import MultiObjectTracker, TwoStageConfig
from ._frames import parse_frame, read_records


SCHEMA = "covryn.detection-frame.v1"
SIZE = 416
TRACKER = dict(
    max_tracks=256, max_detections=256, min_hits=2, max_age_s=0.5,
    measurement_variance=100.0, initial_velocity_variance=40_000.0,
    acceleration_spectral_density=900.0, size_spectral_density=100.0,
    max_mahalanobis_squared=25.0,
)
STAGES = dict(
    low_confidence_threshold=0.10, high_confidence_threshold=0.35,
    new_track_threshold=0.35, max_lost_age_s=1.5, min_reactivation_iou=0.15,
)


def make_tracker(*, video_fps=None, unscored=False, observation_recovery=False, dense=False,
                 shared_motion=False):
    for name, enabled in (("unscored", unscored), ("observation-recovery", observation_recovery),
                          ("dense", dense), ("shared-motion", shared_motion)):
        if not isinstance(enabled, bool):
            raise TypeError(f"{name} must be a bool")
        if enabled and video_fps is None:
            raise ValueError(f"--{name} requires --video-fps")
    if shared_motion and (unscored or dense or observation_recovery):
        raise ValueError("--shared-motion cannot be combined with --unscored, --dense "
                         "or --observation-recovery")
    if dense and not unscored:
        raise ValueError("--dense requires --unscored")
    if dense and observation_recovery:
        raise ValueError("--dense cannot be combined with --observation-recovery")
    if video_fps is not None:
        # track() already scales the longer image dimension to SIZE.
        return MultiObjectTracker.for_video(
            width=SIZE, height=SIZE, fps=video_fps, unscored=unscored,
            observation_recovery=observation_recovery, dense=dense, shared_motion=shared_motion,
        )
    return MultiObjectTracker(**TRACKER, two_stage=TwoStageConfig(**STAGES))


def _add_video_option(parser):
    parser.add_argument(
        "--video-fps", type=float, metavar="FPS",
        help="Use the video tracker at the expected processed frame rate. "
             "Motion still uses the recorded timestamps.",
    )
    parser.add_argument(
        "--unscored", action="store_true",
        help="With --video-fps, give every candidate box equal weight. "
             "Even zero-score detections can start tracks.",
    )
    parser.add_argument(
        "--observation-recovery", action="store_true",
        help="With --video-fps, also check a lost track's last observed location. "
             "A replacement object may inherit the old ID.",
    )
    parser.add_argument(
        "--dense", action="store_true",
        help="Match active and lost tracks together in crowds. Requires --video-fps "
             "and --unscored. Incompatible with --observation-recovery.",
    )
    parser.add_argument(
        "--shared-motion", action="store_true",
        help="Estimate a common frame displacement from provisional matches. "
             "Use with --video-fps alone. Groups moving together can bias the estimate.",
    )


def _video_options(args):
    return dict(video_fps=args.video_fps, unscored=args.unscored,
                observation_recovery=args.observation_recovery, dense=args.dense,
                shared_motion=args.shared_motion)


def track(tracker, timestamp_s, detections, width, height):
    """Update in reference pixels. Keep mapping indices in source row order."""
    scale = SIZE / max(width, height)
    options = {}
    if any("appearance_rgb" in row for row in detections):
        options["appearance_rgb"] = [row.get("appearance_rgb") for row in detections]
    tracks = tracker.update(
        timestamp_s,
        [[coord * scale for coord in row["bbox"]] for row in detections],
        scores=[row["confidence"] for row in detections],
        class_ids=[row["class_id"] for row in detections],
        **options,
    )
    return tracks, tracker.associations()


class Session:
    """Validate the envelope before updating. Publish associations only on success."""

    def __init__(self, *, video_fps=None, unscored=False, observation_recovery=False, dense=False,
                 shared_motion=False):
        options = dict(unscored=unscored, observation_recovery=observation_recovery,
                       dense=dense, shared_motion=shared_motion)
        self.tracker = make_tracker(video_fps=video_fps, **options)
        self.provenance = {} if video_fps is None else dict(
            tracker_profile="video", video_fps=float(video_fps),
        )
        self.provenance.update({name: True for name, enabled in options.items() if enabled})
        self.source = None
        self.last_time = -1.0
        self.last_id = -1

    def update(self, record):
        frame = parse_frame(record)
        if record.get("schema_version") != SCHEMA:
            raise ValueError("Expected " + SCHEMA)
        stream, session = record.get("stream_id"), record.get("session_id")
        if not all(isinstance(s, str) and s.strip() for s in (stream, session)):
            raise ValueError("Missing stream_id or session_id")
        size = record.get("frame_size")
        if (not isinstance(size, list) or len(size) != 2
                or not all(type(n) is int and n > 0 for n in size)):
            raise ValueError("Invalid frame_size")
        source = (stream, session, *size)
        if self.source is not None and self.source != source:
            raise ValueError("Source, session or dimensions changed. Start a new session")
        index = record.get("frame_id")
        if type(index) is not int or index != self.last_id + 1:
            raise ValueError(f"Expected contiguous frame_id {self.last_id + 1}, got {index}")
        if frame.timestamp_s <= self.last_time:
            raise ValueError("Duplicate or late timestamp. Check the source frame times")
        for row, detection in zip(record["detections"], frame.detections):
            if "confidence" not in row or "class_id" not in row:
                raise ValueError("Missing required confidence or class_id")
            x1, y1, x2, y2 = detection.bbox
            if x1 < 0 or y1 < 0 or x2 > size[0] or y2 > size[1]:
                raise ValueError("Detection outside source image")
        tracks, links = track(self.tracker, frame.timestamp_s, record["detections"], *size)
        self.source, self.last_time, self.last_id = source, frame.timestamp_s, index
        # Return states and velocities to source pixels. Predictions can leave the frame.
        scale = max(size) / SIZE
        states = []
        for item in tracks:
            row = asdict(item)
            row["bbox"] = [x * scale for x in item.bbox]
            row["velocity_x"] *= scale
            row["velocity_y"] *= scale
            states.append(row)
        return dict(
            stream_id=stream, session_id=session, frame_id=index,
            timestamp_s=frame.timestamp_s, frame_size=size, tracks=states,
            associations=[asdict(link) for link in links],
            **self.provenance,
        )


def _refinement_inputs(session, records):
    """Pair each confirmed observation with its exact detection in source pixels."""
    for record in records:
        frame = session.update(record)
        detections = record["detections"]
        measured = {link["track_id"]: detections[link["detection_index"]]["bbox"]
                    for link in frame["associations"]}
        emitted = {
            row["id"]: (tuple(row["bbox"]), tuple(measured[row["id"]]))
            for row in frame["tracks"] if row["confirmed"] and row["observed"]
        }
        yield frame["timestamp_s"], emitted, frame


def _refined_frames(session, records, *, fps, profile):
    from itertools import chain

    from .refinement import refine_frames

    stream = _refinement_inputs(session, records)
    first = next(stream, None)
    if first is None:
        return
    for frame, mapping in refine_frames(
        chain((first,), stream), fps=fps, profile=profile, frame_size=first[2]["frame_size"],
    ):
        frame["refinement"] = "fixed_lag_4"
        for row in frame["tracks"]:
            if row["confirmed"] and row["observed"]:
                box, used = mapping[row["id"]]
                row["refined_bbox"] = list(box)
                row["refinement_frames"] = used
        yield frame


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="One detection JSONL file")
    _add_video_option(parser)
    parser.add_argument(
        "--refine", action="store_true",
        help="Add refined boxes using up to four later frames (~160 ms at 25 fps). "
             "Requires --video-fps and either --shared-motion or --unscored --dense. "
             "Offline/recorded video only; delays output. Off by default.",
    )
    args = parser.parse_args(argv)
    can_refine = args.shared_motion or (args.unscored and args.dense)
    if args.refine and (args.video_fps is None or not can_refine):
        parser.error("--refine requires --video-fps and either --shared-motion or --unscored --dense")
    frames = 0
    try:
        session = Session(**_video_options(args))
        if args.refine:
            profile = "dense" if args.dense else "shared_motion"
            outputs = _refined_frames(session, read_records(args.input), fps=args.video_fps,
                                      profile=profile)
            for frame in outputs:
                print(json.dumps(frame, allow_nan=False))
                frames += 1
        else:
            for row in read_records(args.input):
                print(json.dumps(session.update(row), allow_nan=False))
                frames += 1
        if not frames:
            raise ValueError("Empty detection stream")
    except (ValueError, OSError, OverflowError, RuntimeError) as exc:
        parser.error(f"Stopped after {frames} complete frames. Discard partial output. {exc}")


if __name__ == "__main__":
    main()
