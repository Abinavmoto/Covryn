"""Track unordered detector boxes from JSONL, without running a detector.

Run without arguments for a seeded synthetic scene. See
docs/MULTI_OBJECT_TRACKING.md for input, output and association semantics.
"""

from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import random
from typing import Callable, Iterable, Iterator, Sequence

from filterpy_rust import MultiObjectTracker, TrackedObject


DEFAULT_SEED = 20261214
REFERENCE_IOU = 0.5


@dataclass(frozen=True)
class Detection:
    bbox: tuple[float, float, float, float]
    confidence: float = 1.0
    class_id: int | None = None
    # Evaluation metadata only. This field is never passed to the tracker.
    reference_id: str | None = None


@dataclass(frozen=True)
class Frame:
    timestamp_s: float
    detections: tuple[Detection, ...]


@dataclass(frozen=True)
class TrackerSettings:
    max_tracks: int = 256
    max_detections: int = 256
    max_age_s: float = 1.0
    min_hits: int = 2
    max_mahalanobis_squared: float = 16.0
    acceleration_spectral_density: float = 25.0
    size_spectral_density: float = 4.0
    measurement_variance: float = 4.0
    initial_velocity_variance: float = 100.0


def _number(value, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number")
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be a finite number")
    return value


def parse_frame(payload: dict) -> Frame:
    """Validate one JSON frame; absent detections must be an explicit empty list."""
    if not isinstance(payload, dict):
        raise ValueError("each frame must be a JSON object")
    timestamp = _number(payload.get("timestamp_s"), "timestamp_s")
    if timestamp < 0:
        raise ValueError("timestamp_s must be nonnegative")
    detections = payload.get("detections")
    if not isinstance(detections, list):
        raise ValueError("detections must be a list, including [] for an empty frame")
    parsed = []
    for index, detection in enumerate(detections):
        prefix = f"detection {index}"
        if not isinstance(detection, dict):
            raise ValueError(f"{prefix} must be a JSON object")
        bbox = detection.get("bbox")
        if not isinstance(bbox, list) or len(bbox) != 4:
            raise ValueError(f"{prefix} bbox must be [left, top, right, bottom]")
        bbox = tuple(_number(value, f"{prefix} bbox") for value in bbox)
        if bbox[2] <= bbox[0] or bbox[3] <= bbox[1]:
            raise ValueError(f"{prefix} bbox must have positive width and height")
        confidence = _number(detection.get("confidence", 1.0), f"{prefix} confidence")
        if not 0.0 <= confidence <= 1.0:
            raise ValueError(f"{prefix} confidence must be in [0, 1]")
        class_id = detection.get("class_id")
        if class_id is not None and (
            isinstance(class_id, bool) or not isinstance(class_id, int)
            or not 0 <= class_id <= 2**32 - 1
        ):
            raise ValueError(f"{prefix} class_id must be an unsigned 32-bit integer or null")
        reference_id = detection.get("reference_id")
        if reference_id is not None and (
            not isinstance(reference_id, str) or not reference_id
        ):
            raise ValueError(f"{prefix} reference_id must be a nonempty string or null")
        parsed.append(Detection(bbox, confidence, class_id, reference_id))
    return Frame(timestamp, tuple(parsed))


def read_frames(path: str | Path) -> Iterator[Frame]:
    """Read JSONL incrementally, retaining frames with no detections."""
    with Path(path).open(encoding="utf-8-sig") as source:
        for line_number, line in enumerate(source, 1):
            if not line.strip():
                continue
            try:
                yield parse_frame(json.loads(line))
            except (ValueError, TypeError, OverflowError) as exc:
                raise ValueError(f"JSONL line {line_number}: {exc}") from exc


def make_synthetic_frames(seed: int = DEFAULT_SEED) -> list[Frame]:
    """Two separated targets, gaps, shuffled order and one class conflict."""
    rng = random.Random(seed)
    frames = []
    for index in range(40):
        timestamp = index / 10.0
        detections = []

        def add(reference_id: str, cx: float, cy: float, class_id: int, score: float):
            cx += rng.gauss(0.0, 0.3)
            cy += rng.gauss(0.0, 0.3)
            detections.append(Detection(
                (cx - 12.0, cy - 9.0, cx + 12.0, cy + 9.0),
                score, class_id, reference_id,
            ))

        if index not in range(8, 11) and index not in range(20, 32):
            add("part-a", 100.0 + 20.0 * timestamp, 80.0 + 2.0 * timestamp, 0, 0.91)
        if index != 23:
            add("part-b", 230.0 - 8.0 * timestamp, 180.0 - 2.0 * timestamp, 0, 0.88)
        if index == 15:
            # Its box overlaps part-a, but both known class labels disagree.
            add("class-probe", 100.0 + 20.0 * timestamp, 80.0 + 2.0 * timestamp, 1, 0.76)
        rng.shuffle(detections)
        frames.append(Frame(timestamp, tuple(detections)))
    return frames


def _iou(left: Sequence[float], right: Sequence[float]) -> float:
    width = max(0.0, min(left[2], right[2]) - max(left[0], right[0]))
    height = max(0.0, min(left[3], right[3]) - max(left[1], right[1]))
    overlap = width * height
    total = (
        (left[2] - left[0]) * (left[3] - left[1])
        + (right[2] - right[0]) * (right[3] - right[1]) - overlap
    )
    return overlap / total


def _score_references(
    detections: Sequence[Detection], tracks: Sequence[TrackedObject], stats: dict,
) -> None:
    """Post-output diagnostics only; ambiguous comparisons are left unscored."""
    if not any(detection.reference_id is not None for detection in detections):
        return
    candidates = [
        [
            track.id for track in tracks
            if track.observed
            and (detection.class_id is None or track.class_id is None
                 or detection.class_id == track.class_id)
            and _iou(detection.bbox, track.bbox) >= REFERENCE_IOU
        ]
        for detection in detections
    ]
    uses = Counter(track_id for options in candidates for track_id in options)
    label_uses = Counter(
        detection.reference_id for detection in detections
        if detection.reference_id is not None
    )
    for detection, options in zip(detections, candidates):
        if detection.reference_id is None:
            continue
        stats["reference_detection_rows"] += 1
        if (label_uses[detection.reference_id] != 1
                or len(options) != 1 or uses[options[0]] != 1):
            stats["ambiguous_or_unmatched_rows"] += 1
            continue
        stats["unambiguously_scored_rows"] += 1
        track_id = options[0]
        record = stats["by_reference"].setdefault(detection.reference_id, {
            "scored_observations": 0, "emitted_ids": [], "observed_id_changes": 0,
            "last_emitted_id": None,
        })
        if record["last_emitted_id"] is not None and record["last_emitted_id"] != track_id:
            record["observed_id_changes"] += 1
        if track_id not in record["emitted_ids"]:
            record["emitted_ids"].append(track_id)
        record["last_emitted_id"] = track_id
        record["scored_observations"] += 1


def replay(
    frames: Iterable[Frame], settings: TrackerSettings = TrackerSettings(), *,
    emit_frame: Callable[[int, Frame, list[TrackedObject]], None] | None = None,
) -> dict:
    """Consume frames incrementally; optional output does not retain track history."""
    tracker = MultiObjectTracker(**asdict(settings))
    counts = {
        "frames": 0, "input_detections": 0, "frames_without_detections": 0,
        "tracks_created": 0, "tracks_expired": 0, "peak_active_tracks": 0,
        "observed_track_rows": 0, "predicted_track_rows": 0, "tentative_track_rows": 0,
    }
    references = {
        "matching_rule": "unique class-compatible observed output with IoU >= 0.5",
        "reference_detection_rows": 0, "unambiguously_scored_rows": 0,
        "ambiguous_or_unmatched_rows": 0, "by_reference": {},
    }
    previous_ids = set()
    first_time = last_time = None
    tracks = []
    for index, frame in enumerate(frames):
        # The public API validates timestamp order and the whole frame before
        # committing. Do not remove empty frames or supply reference identities.
        tracks = tracker.update(
            frame.timestamp_s,
            [detection.bbox for detection in frame.detections],
            scores=[detection.confidence for detection in frame.detections],
            class_ids=[detection.class_id for detection in frame.detections],
        )
        current_ids = {track.id for track in tracks}
        counts["frames"] += 1
        counts["input_detections"] += len(frame.detections)
        counts["frames_without_detections"] += not frame.detections
        counts["tracks_created"] += len(current_ids - previous_ids)
        counts["tracks_expired"] += len(previous_ids - current_ids)
        counts["peak_active_tracks"] = max(counts["peak_active_tracks"], len(tracks))
        counts["observed_track_rows"] += sum(track.observed for track in tracks)
        counts["predicted_track_rows"] += sum(not track.observed for track in tracks)
        counts["tentative_track_rows"] += sum(not track.confirmed for track in tracks)
        _score_references(frame.detections, tracks, references)
        if emit_frame is not None:
            emit_frame(index, frame, tracks)
        previous_ids = current_ids
        if first_time is None:
            first_time = frame.timestamp_s
        last_time = frame.timestamp_s
    if first_time is None:
        raise ValueError("the input must contain at least one frame")
    return {
        "example": "unordered_detection_tracking",
        "configuration": asdict(settings),
        **counts,
        "duration_s": last_time - first_time,
        "last_active_tracks": [asdict(track) for track in tracks],
        "reference_identity_summary": references,
    }


CSV_FIELDS = [
    "frame_index", "timestamp_s", "input_detections", "track_id", "class_id",
    "left", "top", "right", "bottom", "confidence", "last_seen_s", "age_s",
    "observation_age_s", "hits", "confirmed", "observed", "velocity_x", "velocity_y",
]


def write_frame(writer: csv.DictWriter, index: int, frame: Frame, tracks: list) -> None:
    common = {
        "frame_index": index, "timestamp_s": frame.timestamp_s,
        "input_detections": len(frame.detections),
    }
    if not tracks:
        # A row with a blank track_id preserves frames with no active tracks.
        writer.writerow(common)
    for track in tracks:
        writer.writerow({
            **common, "track_id": track.id, "class_id": track.class_id,
            "left": track.bbox[0], "top": track.bbox[1],
            "right": track.bbox[2], "bottom": track.bbox[3],
            "confidence": track.confidence, "last_seen_s": track.last_seen_s,
            "age_s": track.age_s,
            "observation_age_s": frame.timestamp_s - track.last_seen_s,
            "hits": track.hits, "confirmed": track.confirmed, "observed": track.observed,
            "velocity_x": track.velocity_x, "velocity_y": track.velocity_y,
        })


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-jsonl", type=Path, help="one JSON object per frame")
    parser.add_argument("--output-dir", type=Path, help="export tracking.csv and summary.json")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="synthetic scene seed")
    parser.add_argument("--max-tracks", type=int, default=256)
    parser.add_argument("--max-detections", type=int, default=256)
    parser.add_argument("--max-age-s", type=float, default=1.0)
    parser.add_argument("--min-hits", type=int, default=2)
    parser.add_argument("--gate-threshold", type=float, default=16.0)
    parser.add_argument("--acceleration-spectral-density", type=float, default=25.0)
    parser.add_argument("--size-spectral-density", type=float, default=4.0)
    parser.add_argument("--measurement-variance", type=float, default=4.0)
    parser.add_argument("--initial-velocity-variance", type=float, default=100.0)
    args = parser.parse_args(argv)
    settings = TrackerSettings(
        max_tracks=args.max_tracks, max_detections=args.max_detections,
        max_age_s=args.max_age_s, min_hits=args.min_hits,
        max_mahalanobis_squared=args.gate_threshold,
        acceleration_spectral_density=args.acceleration_spectral_density,
        size_spectral_density=args.size_spectral_density,
        measurement_variance=args.measurement_variance,
        initial_velocity_variance=args.initial_velocity_variance,
    )
    try:
        if args.input_jsonl is None:
            frames = make_synthetic_frames(args.seed)
            source = {
                "kind": "synthetic", "seed": args.seed,
                "description": (
                    "separated moving boxes with Gaussian center noise and shuffled order"
                ),
                "short_occlusion_frames": [8, 9, 10],
                "long_occlusion_frames": list(range(20, 32)),
                "empty_detection_frames": [23], "different_class_frame": 15,
            }
        else:
            frames = read_frames(args.input_jsonl)
            source = {"kind": "jsonl", "path": str(args.input_jsonl)}
        if args.output_dir is None:
            summary = replay(frames, settings)
        else:
            args.output_dir.mkdir(parents=True, exist_ok=True)
            with (args.output_dir / "tracking.csv").open(
                "w", newline="", encoding="utf-8"
            ) as destination:
                writer = csv.DictWriter(destination, fieldnames=CSV_FIELDS)
                writer.writeheader()

                def emit(index, frame, tracks):
                    write_frame(writer, index, frame, tracks)

                summary = replay(
                    frames, settings, emit_frame=emit,
                )
        summary["source"] = source
        encoded = json.dumps(summary, indent=2, allow_nan=False) + "\n"
        if args.output_dir is not None:
            (args.output_dir / "summary.json").write_text(encoded, encoding="utf-8")
        print(encoded, end="")
    except (ValueError, TypeError, OverflowError, OSError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
