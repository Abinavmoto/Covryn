"""Compare tracker policies on identical, deterministic detection streams.

This is a behavioral regression fixture, not a real-data accuracy benchmark.
Reference labels are used only after tracking, and ambiguous overlaps remain
unscored. Run with --output to save the complete reproducible JSON report.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path

from covryn import MultiObjectTracker, TwoStageConfig

if __package__:
    from .multi_object_tracking import Detection, Frame, _iou, _score_references
else:
    from multi_object_tracking import Detection, Frame, _iou, _score_references


SETTINGS = {
    "max_tracks": 64,
    "max_detections": 64,
    "max_age_s": 0.4,
    "min_hits": 2,
    "max_mahalanobis_squared": 16.0,
    "acceleration_spectral_density": 25.0,
    "size_spectral_density": 4.0,
    "measurement_variance": 4.0,
    "initial_velocity_variance": 100.0,
}
TWO_STAGE = TwoStageConfig(max_lost_age_s=2.0, min_reactivation_iou=0.2)


def _reorder(detections: list[Detection], index: int) -> tuple[Detection, ...]:
    if not detections:
        return ()
    offset = index % len(detections)
    detections = detections[offset:] + detections[:offset]
    return tuple(reversed(detections)) if index % 2 else tuple(detections)


def weak_and_occluded_frames() -> list[Frame]:
    """One target, ten weak observations, ten hidden frames, and weak clutter."""
    frames = []
    for index in range(50):
        timestamp = index / 10.0
        detections = []
        if not 25 <= index < 35:
            left = 20.0 + 10.0 * timestamp
            score = 0.3 if 10 <= index < 20 else 0.9
            detections.append(Detection((left, 0.0, left + 20.0, 30.0), score, 1, "target"))
        for clutter_index, score in enumerate((0.05, 0.2, 0.35)):
            left = 600.0 + 100.0 * clutter_index + (index % 3 - 1) * 0.1
            detections.append(Detection((left, 0.0, left + 12.0, 20.0), score, 1))
        frames.append(Frame(timestamp, _reorder(detections, index)))
    return frames


def crossing_frames() -> list[Frame]:
    """Two same-class crossing pairs in separate lanes, including exact overlap."""
    frames = []
    for index in range(41):
        detections = []
        for lane in range(2):
            for direction in range(2):
                center = 20.0 + 2.0 * index if direction == 0 else 100.0 - 2.0 * index
                top = 100.0 * lane
                score = 0.3 if 10 <= index < 16 and direction == 0 else 0.9
                detections.append(Detection(
                    (center - 8.0, top, center + 8.0, top + 20.0),
                    score, 1, f"lane-{lane}-direction-{direction}",
                ))
        frames.append(Frame(index / 10.0, _reorder(detections, index)))
    return frames


def input_fingerprint(frames: list[Frame]) -> str:
    # Exclude evaluation-only labels: this digest covers precisely the values
    # supplied to the tracker, including ordering and empty frames.
    payload = [
        {
            "timestamp_s": frame.timestamp_s,
            "boxes": [d.bbox for d in frame.detections],
            "scores": [d.confidence for d in frame.detections],
            "class_ids": [d.class_id for d in frame.detections],
        }
        for frame in frames
    ]
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


def evaluate(frames: list[Frame], *, two_stage: TwoStageConfig | None) -> dict:
    tracker = MultiObjectTracker(**SETTINGS, two_stage=two_stage)
    counts = {
        "frames": 0,
        "input_detections": 0,
        "tracks_created": 0,
        "tracks_expired": 0,
        "reactivations": 0,
        "single_stage_matches": 0,
        "high_confidence_matches": 0,
        "low_confidence_matches": 0,
        "ignored_detections": 0,
        "suppressed_births": 0,
        "peak_active_tracks": 0,
        "peak_retained_tracks": 0,
        "unreferenced_observed_track_rows": 0,
    }
    references = {
        "matching_rule": "unique class-compatible observed output with IoU >= 0.5",
        "reference_detection_rows": 0,
        "unambiguously_scored_rows": 0,
        "ambiguous_or_unmatched_rows": 0,
        "by_reference": {},
    }
    for frame in frames:
        tracks = tracker.update(
            frame.timestamp_s,
            [d.bbox for d in frame.detections],
            scores=[d.confidence for d in frame.detections],
            class_ids=[d.class_id for d in frame.detections],
        )
        diagnostics = tracker.diagnostics()
        counts["frames"] += 1
        counts["input_detections"] += len(frame.detections)
        counts["tracks_created"] += len(diagnostics.new_track_ids)
        counts["tracks_expired"] += len(diagnostics.expired_track_ids)
        counts["reactivations"] += len(diagnostics.reactivated_track_ids)
        for name in ("single_stage_matches", "high_confidence_matches", "low_confidence_matches",
                     "ignored_detections", "suppressed_births"):
            counts[name] += getattr(diagnostics, name)
        counts["peak_active_tracks"] = max(counts["peak_active_tracks"], len(tracks))
        counts["peak_retained_tracks"] = max(
            counts["peak_retained_tracks"], len(tracks) + len(tracker.lost_tracks())
        )
        labeled = [d for d in frame.detections if d.reference_id is not None]
        counts["unreferenced_observed_track_rows"] += sum(
            track.observed and not any(
                (d.class_id is None or track.class_id is None or d.class_id == track.class_id)
                and _iou(d.bbox, track.bbox) >= 0.5 for d in labeled
            )
            for track in tracks
        )
        _score_references(frame.detections, tracks, references)
    references["total_observed_id_changes"] = sum(
        record["observed_id_changes"] for record in references["by_reference"].values()
    )
    references["distinct_ids_per_reference"] = {
        name: len(record["emitted_ids"]) for name, record in references["by_reference"].items()
    }
    return {"counts": counts, "reference_identity_summary": references}


def report() -> dict:
    scenes = {}
    for name, frames in (
        ("weak_detections_clutter_and_occlusion", weak_and_occluded_frames()),
        ("two_crossing_pairs", crossing_frames()),
    ):
        scenes[name] = {
            "input_sha256": input_fingerprint(frames),
            "single_stage": evaluate(frames, two_stage=None),
            "two_stage": evaluate(frames, two_stage=TWO_STAGE),
        }
    return {
        "protocol_version": 1,
        "fixture": "deterministic_numeric_detections",
        "configuration": SETTINGS,
        "two_stage_configuration": asdict(TWO_STAGE),
        "interpretation": {
            "inputs": "Both modes receive identical boxes, scores, classes, order, and timestamps.",
            "identity": "Labels are used only after tracking; ambiguous or unmatched overlaps remain unscored.",
            "gaps": "ID changes after expiry are counted, including intentional lifecycle changes.",
            "clutter": "Unreferenced observed rows are known synthetic clutter here, not a real-data false-positive rate.",
            "limits": "This fixture measures policy behavior, not HOTA, IDF1, detector accuracy, or runtime.",
        },
        "scenes": scenes,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="write the complete JSON report to this path")
    args = parser.parse_args(argv)
    result = report()
    rendered = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    print(rendered, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
