"""Compare association costs on exact shared synthetic detection streams.

The input-row audit API supplies each assignment; this example never tries to
recover it by matching estimated output boxes. Reference labels are joined only
after tracking and are never passed to Covryn. Explicitly ambiguous crossing
rows remain visible in the audit but are excluded from the identity summary.

These are deterministic policy diagnostics, not HOTA, IDF1, detector accuracy,
real-camera tracking quality or a performance benchmark. The returning-target
counterexample deliberately records a case where Gaussian likelihood is worse.
Run with --output to save the complete inputs, assignments and source hashes.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
from importlib import metadata
import inspect
import json
from pathlib import Path
import platform
import sys

from covryn import MultiObjectTracker, TwoStageConfig


SETTINGS = {
    "max_tracks": 16,
    "max_detections": 16,
    "max_age_s": 1.0,
    "min_hits": 2,
    "max_mahalanobis_squared": 16.0,
    "acceleration_spectral_density": 25.0,
    "size_spectral_density": 4.0,
    "measurement_variance": 4.0,
    "initial_velocity_variance": 100.0,
}
METRICS = ("mahalanobis", "gaussian_likelihood")


@dataclass(frozen=True)
class Detection:
    bbox: tuple[float, float, float, float]
    reference_id: str
    identity_ambiguous: bool = False
    confidence: float = 0.9
    class_id: int = 1


@dataclass(frozen=True)
class Frame:
    timestamp_s: float
    detections: tuple[Detection, ...]


@dataclass(frozen=True)
class Scene:
    name: str
    description: str
    frames: tuple[Frame, ...]
    two_stage: TwoStageConfig | None = None


def _box(center_x: float, center_y: float, reference_id: str,
         *, identity_ambiguous: bool = False) -> Detection:
    """All fixtures use same-class boxes of width 10 and height 20."""
    return Detection(
        (center_x - 5.0, center_y - 10.0,
         center_x + 5.0, center_y + 10.0),
        reference_id,
        identity_ambiguous=identity_ambiguous,
    )


def stale_competition_frames(*, returning_stale_target: bool = False) -> tuple[Frame, ...]:
    """Competing tracks differ mainly in how recently they were observed.

    ID 1 starts at x=3 and has no observation for the next eight frames.
    ID 2 starts at x=0 and is repeatedly observed there. At t=0.9, the one
    detection is either ID 2's target moving to x=1, or the genuinely returning
    ID 1 target at x=3. These labels specify the synthetic scenario; the
    measurements alone do not prove either physical identity.
    """
    frames = [Frame(0.0, (_box(3.0, 0.0, "stale_target"),
                          _box(0.0, 0.0, "fresh_target")))]
    frames.extend(Frame(index / 10.0, (_box(0.0, 0.0, "fresh_target"),))
                  for index in range(1, 9))
    reference = "stale_target" if returning_stale_target else "fresh_target"
    center = 3.0 if returning_stale_target else 1.0
    frames.append(Frame(0.9, (_box(center, 0.0, reference),)))
    return tuple(frames)


def separated_frames() -> tuple[Frame, ...]:
    """Separated moving targets, variable sampling and a fully empty frame."""
    frames = []
    for index, timestamp in enumerate((0.0, 0.07, 0.19, 0.34, 0.52,
                                       0.67, 0.89, 1.12, 1.29, 1.48)):
        detections = []
        if index not in (4, 5):
            detections.append(_box(5.0 * timestamp, 0.0, "left_lane"))
        if index != 5:
            detections.append(_box(100.0 - 4.0 * timestamp, 60.0, "right_lane"))
        if index % 2:
            detections.reverse()
        frames.append(Frame(timestamp, tuple(detections)))
    return tuple(frames)


def crossing_frames() -> tuple[Frame, ...]:
    """Opposite same-class motion with exact overlap and changing input order.

    Rows within five coordinate units of each other are deliberately marked
    identity-ambiguous. The full assignments are still reported. This fixture
    cannot establish that either policy resolves crossings in real footage.
    """
    frames = []
    for index in range(21):
        timestamp = index / 10.0
        left = -10.0 + 10.0 * timestamp
        right = 10.0 - 10.0 * timestamp
        ambiguous = abs(left - right) <= 5.0
        detections = [
            _box(left, 0.0, "rightward", identity_ambiguous=ambiguous),
            _box(right, 0.0, "leftward", identity_ambiguous=ambiguous),
        ]
        if index % 2:
            detections.reverse()
        frames.append(Frame(timestamp, tuple(detections)))
    return tuple(frames)


def scenes() -> tuple[Scene, ...]:
    competition = stale_competition_frames()
    return (
        Scene(
            "stale_prediction_competition",
            "The final detection belongs to the repeatedly observed target. "
            "An older, less certain prediction competes for the same detection.",
            competition,
        ),
        Scene(
            "stale_prediction_competition_two_stage",
            "Exactly the same input as stale_prediction_competition, with the "
            "confidence cascade enabled. All scores are high and both tracks "
            "remain active, so this isolates the high-confidence cost ranking.",
            competition,
            TwoStageConfig(),
        ),
        Scene(
            "legitimate_stale_return_counterexample",
            "The fresh target disappears at the final frame and the older "
            "target really returns at x=3. Penalizing a diffuse prediction can "
            "favor the wrong, fresher identity. The reference identity is a "
            "synthetic annotation, not evidence available to the tracker.",
            stale_competition_frames(returning_stale_target=True),
        ),
        Scene(
            "separated_variable_dt_and_gap",
            "Two separated constant-velocity targets with irregular source "
            "timestamps, shuffled input order, a short occlusion and an empty "
            "frame. Every observation gap is shorter than active retention.",
            separated_frames(),
        ),
        Scene(
            "same_class_crossing",
            "Two same-class targets pass through exact overlap. Assignments "
            "are audited even in the explicitly ambiguous central interval; "
            "identity-change counts exclude those annotated rows.",
            crossing_frames(),
        ),
    )


def tracker_inputs(frames: tuple[Frame, ...]) -> list[dict]:
    """Return precisely the values sent to update, with no reference labels."""
    return [
        {
            "timestamp_s": frame.timestamp_s,
            "boxes": [list(detection.bbox) for detection in frame.detections],
            "scores": [detection.confidence for detection in frame.detections],
            "class_ids": [detection.class_id for detection in frame.detections],
        }
        for frame in frames
    ]


def input_fingerprint(inputs: list[dict]) -> str:
    payload = json.dumps(inputs, sort_keys=True, separators=(",", ":"),
                         allow_nan=False).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def evaluate(scene: Scene, association_metric: str) -> dict:
    tracker = MultiObjectTracker(
        **SETTINGS, two_stage=scene.two_stage,
        association_metric=association_metric,
    )
    inputs = tracker_inputs(scene.frames)
    references = {}
    history = []
    stage_counts = {}
    counts = {
        "frames": len(inputs),
        "input_detections": sum(len(frame["boxes"]) for frame in inputs),
        "assigned_detections": 0,
        "unassigned_detections": 0,
        "ambiguous_reference_rows": 0,
        "scored_reference_rows": 0,
        "tracks_created": 0,
        "tracks_expired": 0,
        "reactivations": 0,
        "peak_active_tracks": 0,
        "peak_retained_tracks": 0,
    }
    tracks = []
    lost = []
    for frame_index, (frame, numeric) in enumerate(zip(scene.frames, inputs)):
        # Only these numeric values cross the tracker boundary. The audit is
        # joined to reference annotations after the update has completed.
        tracks = tracker.update(
            numeric["timestamp_s"], numeric["boxes"],
            scores=numeric["scores"], class_ids=numeric["class_ids"],
        )
        assignments = tracker.associations()
        assigned = {item.detection_index: item for item in assignments}
        if len(assigned) != len(assignments):
            raise RuntimeError("association audit assigned an input row more than once")
        if any(index < 0 or index >= len(frame.detections) for index in assigned):
            raise RuntimeError("association audit returned an out-of-range input row")
        if len({item.track_id for item in assignments}) != len(assignments):
            raise RuntimeError("association audit assigned a track more than once")
        observed_ids = {track.id for track in tracks if track.observed}
        if {item.track_id for item in assignments} != observed_ids:
            raise RuntimeError("association audit disagrees with observed output tracks")

        diagnostics = tracker.diagnostics()
        lost = tracker.lost_tracks()
        counts["tracks_created"] += len(diagnostics.new_track_ids)
        counts["tracks_expired"] += len(diagnostics.expired_track_ids)
        counts["reactivations"] += len(diagnostics.reactivated_track_ids)
        counts["peak_active_tracks"] = max(counts["peak_active_tracks"], len(tracks))
        counts["peak_retained_tracks"] = max(
            counts["peak_retained_tracks"], len(tracks) + len(lost)
        )
        rows = []
        for detection_index, detection in enumerate(frame.detections):
            assignment = assigned.get(detection_index)
            track_id = None if assignment is None else assignment.track_id
            stage = None if assignment is None else assignment.stage
            rows.append({
                "detection_index": detection_index,
                "reference_id": detection.reference_id,
                "identity_ambiguous": detection.identity_ambiguous,
                "track_id": track_id,
                "stage": stage,
                "scored_for_identity": (
                    assignment is not None and not detection.identity_ambiguous
                ),
            })
            reference = references.setdefault(detection.reference_id, {
                "input_rows": 0,
                "assigned_rows": 0,
                "unassigned_rows": 0,
                "ambiguous_rows": 0,
                "scored_rows": 0,
                "assigned_track_ids": [],
                "scored_track_ids": [],
                "last_assigned_track_id": None,
                "last_scored_track_id": None,
                "id_changes_across_scored_assignments": 0,
            })
            reference["input_rows"] += 1
            if detection.identity_ambiguous:
                reference["ambiguous_rows"] += 1
                counts["ambiguous_reference_rows"] += 1
            if assignment is None:
                reference["unassigned_rows"] += 1
                counts["unassigned_detections"] += 1
                continue
            reference["assigned_rows"] += 1
            counts["assigned_detections"] += 1
            stage_counts[stage] = stage_counts.get(stage, 0) + 1
            if track_id not in reference["assigned_track_ids"]:
                reference["assigned_track_ids"].append(track_id)
            reference["last_assigned_track_id"] = track_id
            if detection.identity_ambiguous:
                continue
            previous = reference["last_scored_track_id"]
            if previous is not None and previous != track_id:
                reference["id_changes_across_scored_assignments"] += 1
            if track_id not in reference["scored_track_ids"]:
                reference["scored_track_ids"].append(track_id)
            reference["last_scored_track_id"] = track_id
            reference["scored_rows"] += 1
            counts["scored_reference_rows"] += 1
        history.append({
            "frame_index": frame_index,
            "timestamp_s": frame.timestamp_s,
            "detection_assignments": rows,
            "active_track_ids": [track.id for track in tracks],
            "observed_track_ids": [track.id for track in tracks if track.observed],
            "lost_track_ids": [track.id for track in lost],
            "diagnostics": asdict(diagnostics),
        })
    return {
        "association_metric": association_metric,
        "input_sha256": input_fingerprint(inputs),
        "counts": counts,
        "assignment_stages": stage_counts,
        "reference_identity_summary": {
            "rule": (
                "Join reference labels to original detection_index after update. "
                "Count ID changes between consecutive assigned, non-ambiguous "
                "rows of a reference, including across gaps. This is not the "
                "official MOT identity-switch metric."
            ),
            "total_id_changes_across_scored_assignments": sum(
                record["id_changes_across_scored_assignments"]
                for record in references.values()
            ),
            "by_reference": references,
        },
        "terminal": {
            "active_track_ids": [track.id for track in tracks],
            "observed_track_ids": [track.id for track in tracks if track.observed],
            "lost_track_ids": [track.id for track in lost],
            "last_assigned_id_by_reference": {
                name: record["last_assigned_track_id"]
                for name, record in references.items()
            },
        },
        "frames": history,
    }


def _file_sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None


def provenance() -> dict:
    root = Path(__file__).resolve().parents[1]
    try:
        distribution_version = metadata.version("filterpy-rust")
    except metadata.PackageNotFoundError:
        distribution_version = None
    wrapper = Path(inspect.getfile(MultiObjectTracker))
    native = sys.modules.get("filterpy_rust._core")
    native_path = getattr(native, "__file__", None)
    return {
        "python_version": platform.python_version(),
        "distribution": "filterpy-rust",
        "distribution_version": distribution_version,
        "installed_wrapper_sha256": _file_sha256(wrapper),
        "installed_native_sha256": (
            _file_sha256(Path(native_path)) if native_path else None
        ),
        "repository_file_sha256": {
            name: _file_sha256(root / name)
            for name in (
                "src/tracking.rs", "src/python_tracking.rs",
                "python/filterpy_rust/tracking.py", "python/covryn/tracking.py",
                "examples/association_policy.py",
            )
        },
        "scope": (
            "Repository hashes identify available source files; installed "
            "module hashes identify the code used in this run. Missing files "
            "have null hashes. Source hashes alone do not attest that a native "
            "binary was built from that source."
        ),
    }


def report() -> dict:
    results = {}
    for scene in scenes():
        inputs = tracker_inputs(scene.frames)
        fingerprint = input_fingerprint(inputs)
        policies = {metric: evaluate(scene, metric) for metric in METRICS}
        if any(result["input_sha256"] != fingerprint for result in policies.values()):
            raise RuntimeError("association policies received different numeric inputs")
        results[scene.name] = {
            "description": scene.description,
            "two_stage_configuration": (
                asdict(scene.two_stage) if scene.two_stage is not None else None
            ),
            "input_sha256": fingerprint,
            "inputs": inputs,
            "policies": policies,
        }
    return {
        "protocol_version": 1,
        "fixture": "deterministic_association_cost_comparison",
        "configuration": SETTINGS,
        "input_hash_format": (
            "SHA-256 of UTF-8 json.dumps(inputs, sort_keys=True, "
            "separators=(',', ':'), allow_nan=False). Includes original input "
            "order, timestamps and empty frames; excludes reference labels."
        ),
        "interpretation": {
            "association": (
                "Exact input-row assignments come from tracker.associations(); "
                "no output-IoU matching is used."
            ),
            "identity": (
                "Synthetic reference labels are evaluated only after tracking. "
                "An assignment reports an algorithmic decision, not verified "
                "physical identity."
            ),
            "crossing": (
                "The crossing scene marks both rows ambiguous when center "
                "separation is at most five coordinate units. Their assignment "
                "records are preserved but do not update scored ID histories."
            ),
            "tradeoff": (
                "Likelihood penalizes diffuse predictions and can protect a "
                "fresh track from stale competition. It can also select that "
                "fresh track incorrectly when the older target really returns."
            ),
            "limits": (
                "These fixtures are not HOTA, IDF1, detector accuracy, "
                "real-camera validation or runtime measurements. They do not "
                "establish a universally better association policy."
            ),
        },
        "provenance": provenance(),
        "scenes": results,
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path,
                        help="write the complete reproducible JSON report to this path")
    args = parser.parse_args(argv)
    result = report()
    rendered = json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
    summary = {
        "fixture": result["fixture"],
        "interpretation": result["interpretation"],
        "scenes": {
            name: {
                "input_sha256": scene["input_sha256"],
                "policies": {
                    metric: {
                        "counts": policy["counts"],
                        "scored_id_changes": policy["reference_identity_summary"][
                            "total_id_changes_across_scored_assignments"
                        ],
                        "terminal": policy["terminal"],
                    }
                    for metric, policy in scene["policies"].items()
                },
            }
            for name, scene in result["scenes"].items()
        },
    }
    print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
