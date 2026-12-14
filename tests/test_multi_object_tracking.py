"""Public tracker and replay contracts, using numeric detections only."""

import contextlib
import csv
from dataclasses import replace
import io
import json
from pathlib import Path
import tempfile
import unittest

from filterpy_rust import MultiObjectTracker
from examples import multi_object_tracking as example


class MultiObjectTrackerTests(unittest.TestCase):
    def test_ids_follow_motion_when_detection_order_changes(self):
        tracker = MultiObjectTracker(min_hits=2)
        first = tracker.update(
            0.0, [[0.0, 0.0, 10.0, 10.0], [100.0, 0.0, 110.0, 10.0]],
            scores=[0.8, 0.9], class_ids=[1, 1],
        )
        first_by_side = {track.bbox[0] < 50.0: track.id for track in first}
        self.assertTrue(all(not track.confirmed for track in first))
        second = tracker.update(
            0.1, [[101.0, 0.0, 111.0, 10.0], [1.0, 0.0, 11.0, 10.0]],
            scores=[0.9, 0.8], class_ids=[1, 1],
        )
        self.assertEqual(
            {track.bbox[0] < 50.0: track.id for track in second}, first_by_side
        )
        self.assertEqual([track.id for track in second], sorted(track.id for track in second))
        self.assertTrue(all(track.confirmed and track.observed for track in second))
        self.assertTrue(all(track.hits == 2 for track in second))

    def test_empty_frame_predicts_and_expiry_precedes_reassociation(self):
        tracker = MultiObjectTracker(max_age_s=0.5, min_hits=1)
        initial = tracker.update(0.0, [[0.0, 0.0, 10.0, 10.0]])[0]
        predicted = tracker.update(0.2, [])[0]
        self.assertEqual(predicted.id, initial.id)
        self.assertFalse(predicted.observed)
        self.assertEqual(predicted.last_seen_s, 0.0)
        self.assertAlmostEqual(predicted.age_s, 0.2)
        self.assertEqual(len(tracker.update(0.5, [])), 1)
        self.assertEqual(tracker.update(0.5001, []), [])
        returned = tracker.update(0.6, [[0.0, 0.0, 10.0, 10.0]])[0]
        self.assertNotEqual(returned.id, initial.id)
        self.assertEqual(returned.hits, 1)
        self.assertEqual(returned.age_s, 0.0)

    def test_incompatible_known_class_creates_another_track(self):
        tracker = MultiObjectTracker(min_hits=1)
        first = tracker.update(0.0, [[0.0, 0.0, 10.0, 10.0]], class_ids=[1])[0]
        second = tracker.update(0.1, [[0.0, 0.0, 10.0, 10.0]], class_ids=[2])
        self.assertEqual(len(second), 2)
        previous = next(track for track in second if track.id == first.id)
        new = next(track for track in second if track.id != first.id)
        self.assertFalse(previous.observed)
        self.assertEqual(previous.class_id, 1)
        self.assertTrue(new.observed)
        self.assertEqual(new.class_id, 2)

    def test_unknown_class_can_match_a_known_class(self):
        tracker = MultiObjectTracker()
        first = tracker.update(0.0, [[0.0, 0.0, 10.0, 10.0]], class_ids=[3])[0]
        second = tracker.update(0.1, [[0.1, 0.0, 10.1, 10.0]], class_ids=[None])
        self.assertEqual(len(second), 1)
        self.assertEqual(second[0].id, first.id)
        self.assertTrue(second[0].observed)

    def test_invalid_python_inputs_do_not_commit_a_frame(self):
        tracker = MultiObjectTracker()
        box = [[0.0, 0.0, 10.0, 10.0]]
        initial = tracker.update(0.0, box, class_ids=[1])[0]
        invalid = [
            ([[0.0, 0.0, 10.0]], {}),
            ([0.0, 0.0, 10.0, 10.0], {}),
            ([[0.0, 0.0, float("nan"), 10.0]], {}),
            ([[10.0, 0.0, 0.0, 10.0]], {}),
            (box, {"scores": [float("nan")]}),
            (box, {"scores": [1.1]}),
            (box, {"scores": []}),
            (box, {"class_ids": [1.0]}),
            (box, {"class_ids": [True]}),
            (box, {"class_ids": [-1]}),
            (box, {"class_ids": [2**32]}),
            (box, {"class_ids": []}),
        ]
        for boxes, options in invalid:
            with self.subTest(boxes=boxes, options=options):
                with self.assertRaises((ValueError, TypeError, OverflowError)):
                    tracker.update(0.1, boxes, **options)
        valid = tracker.update(0.1, box, class_ids=[1])
        self.assertEqual(len(valid), 1)
        self.assertEqual(valid[0].id, initial.id)
        self.assertEqual(valid[0].hits, 2)

    def test_invalid_time_and_capacity_do_not_delete_existing_tracks(self):
        tracker = MultiObjectTracker(max_tracks=1, max_detections=2)
        box = [[0.0, 0.0, 10.0, 10.0]]
        initial = tracker.update(0.0, box)[0]
        for timestamp in (0.0, -0.1, float("nan"), float("inf")):
            with self.subTest(timestamp=timestamp):
                with self.assertRaises((ValueError, TypeError)):
                    tracker.update(timestamp, [])
        with self.assertRaises(ValueError):
            tracker.update(0.1, box + [[100.0, 100.0, 110.0, 110.0]])
        valid = tracker.update(0.1, box)
        self.assertEqual(len(valid), 1)
        self.assertEqual(valid[0].id, initial.id)
        self.assertEqual(valid[0].hits, 2)

    def test_reset_starts_an_independent_stream(self):
        tracker = MultiObjectTracker()
        initial = tracker.update(5.0, [[0.0, 0.0, 10.0, 10.0]])[0]
        tracker.update(5.1, [])
        tracker.reset()
        restarted = tracker.update(0.0, [[100.0, 100.0, 110.0, 110.0]])[0]
        self.assertEqual(restarted.id, initial.id)
        self.assertEqual(restarted.hits, 1)
        self.assertEqual(restarted.age_s, 0.0)


class MultiObjectReplayTests(unittest.TestCase):
    def test_synthetic_scene_demonstrates_gaps_expiry_and_class_compatibility(self):
        frames = example.make_synthetic_frames()
        outputs = []
        summary = example.replay(
            frames, emit_frame=lambda index, frame, tracks: outputs.append(tracks)
        )
        self.assertEqual(summary["frames"], 40)
        self.assertEqual(summary["frames_without_detections"], 1)
        self.assertEqual(summary["tracks_created"], 4)
        self.assertEqual(summary["tracks_expired"], 2)
        references = summary["reference_identity_summary"]
        self.assertEqual(references["ambiguous_or_unmatched_rows"], 0)
        self.assertEqual(len(references["by_reference"]["part-a"]["emitted_ids"]), 2)
        self.assertEqual(len(references["by_reference"]["part-b"]["emitted_ids"]), 1)
        self.assertEqual(len(references["by_reference"]["class-probe"]["emitted_ids"]), 1)
        old_a, new_a = references["by_reference"]["part-a"]["emitted_ids"]
        for index in (8, 9, 10):
            prediction = next(track for track in outputs[index] if track.id == old_a)
            self.assertFalse(prediction.observed)
        self.assertTrue(any(track.id == old_a and track.observed for track in outputs[11]))
        self.assertFalse(any(track.id == old_a for track in outputs[31]))
        self.assertTrue(any(track.id == new_a and track.observed for track in outputs[32]))
        self.assertTrue(all(not track.observed for track in outputs[23]))

    def test_reference_labels_are_not_used_for_association(self):
        frames = example.make_synthetic_frames()
        without_references = [
            replace(frame, detections=tuple(
                replace(detection, reference_id=None) for detection in frame.detections
            ))
            for frame in frames
        ]
        labeled_outputs, unlabeled_outputs = [], []
        example.replay(frames, emit_frame=lambda i, f, tracks: labeled_outputs.append(tracks))
        summary = example.replay(
            without_references,
            emit_frame=lambda i, f, tracks: unlabeled_outputs.append(tracks),
        )
        self.assertEqual(labeled_outputs, unlabeled_outputs)
        self.assertEqual(summary["reference_identity_summary"]["reference_detection_rows"], 0)

    def test_duplicate_reference_labels_are_unscored_without_affecting_tracking(self):
        frame = example.Frame(0.0, (
            example.Detection((0.0, 0.0, 10.0, 10.0), reference_id="duplicate"),
            example.Detection((100.0, 0.0, 110.0, 10.0), reference_id="duplicate"),
        ))
        summary = example.replay([frame])
        self.assertEqual(summary["tracks_created"], 2)
        references = summary["reference_identity_summary"]
        self.assertEqual(references["reference_detection_rows"], 2)
        self.assertEqual(references["unambiguously_scored_rows"], 0)
        self.assertEqual(references["ambiguous_or_unmatched_rows"], 2)
        self.assertEqual(references["by_reference"], {})

    def test_jsonl_cli_preserves_fully_empty_frames_in_csv(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.jsonl"
            payloads = [
                {"timestamp_s": 0.0, "detections": []},
                {"timestamp_s": 0.1, "detections": [{"bbox": [0, 0, 10, 10]}]},
                {"timestamp_s": 0.2, "detections": []},
            ]
            path.write_text("\n".join(json.dumps(frame) for frame in payloads), encoding="utf-8")
            output = Path(directory) / "output"
            with contextlib.redirect_stdout(io.StringIO()) as captured:
                self.assertEqual(example.main([
                    "--input-jsonl", str(path), "--output-dir", str(output),
                ]), 0)
            summary = json.loads(captured.getvalue())
            self.assertEqual(summary["frames_without_detections"], 2)
            self.assertEqual(json.loads((output / "summary.json").read_text()), summary)
            with (output / "tracking.csv").open(newline="") as source:
                rows = list(csv.DictReader(source))
            self.assertEqual([row["timestamp_s"] for row in rows], ["0.0", "0.1", "0.2"])
            self.assertEqual(rows[0]["track_id"], "")
            self.assertEqual(rows[1]["observed"], "True")
            self.assertEqual(rows[2]["observed"], "False")

    def test_jsonl_rejects_invalid_or_implicit_frame_data(self):
        invalid = [
            {"timestamp_s": 0.0},
            {"timestamp_s": True, "detections": []},
            {"timestamp_s": -0.1, "detections": []},
            {"timestamp_s": 0.0, "detections": [{"bbox": [0, 0, 0, 10]}]},
            {"timestamp_s": 0.0, "detections": [{"bbox": [0, 0, 10, 10], "class_id": 1.0}]},
            {"timestamp_s": 0.0, "detections": [{"bbox": [0, 0, 10, 10], "confidence": 2}]},
        ]
        for payload in invalid:
            with self.subTest(payload=payload):
                with self.assertRaises(ValueError):
                    example.parse_frame(payload)


if __name__ == "__main__":
    unittest.main()
