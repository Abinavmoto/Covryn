"""Public confidence-association, recovery, and transactional contracts."""

from dataclasses import FrozenInstanceError, replace
import math
import unittest

from filterpy_rust import AssociationDiagnostics, MultiObjectTracker, TwoStageConfig
from examples import two_stage_tracking as example


BOX = [[0.0, 0.0, 10.0, 10.0]]


class TwoStageTrackingTests(unittest.TestCase):
    def tracker(self, **options):
        settings = dict(max_age_s=0.25, min_hits=1, two_stage=TwoStageConfig(max_lost_age_s=1.0))
        settings.update(options)
        return MultiObjectTracker(**settings)

    def test_thresholds_are_inclusive_and_weak_boxes_cannot_create_tracks(self):
        tracker = self.tracker()
        boxes = [[x, 0.0, x + 10.0, 10.0] for x in range(0, 600, 100)]
        output = tracker.update(0.0, boxes, scores=[0.099, 0.1, 0.599, 0.6, 0.699, 0.7])
        self.assertEqual(len(output), 1)
        self.assertEqual(output[0].bbox, tuple(boxes[-1]))
        self.assertEqual(tracker.diagnostics().new_track_ids, (1,))
        self.assertEqual(tracker.diagnostics().suppressed_births, 5)
        self.assertEqual(tracker.diagnostics().ignored_detections, 1)
        tracker.update(0.125, boxes[-1:], scores=[0.6])
        self.assertEqual(tracker.diagnostics().high_confidence_matches, 1)
        tracker.update(0.25, boxes[-1:], scores=[0.1])
        self.assertEqual(tracker.diagnostics().low_confidence_matches, 1)
        output = tracker.update(0.375, boxes[-1:], scores=[0.099])
        self.assertFalse(output[0].observed)
        self.assertEqual(output[0].hits, 3)

    def test_high_stage_precedes_a_closer_low_confidence_match(self):
        tracker = self.tracker()
        tracker.update(0.0, BOX, scores=[0.9])
        output = tracker.update(0.125, BOX + [[3.0, 0.0, 13.0, 10.0]], scores=[0.3, 0.9])
        self.assertEqual(len(output), 1)
        self.assertEqual(output[0].confidence, 0.9)
        self.assertGreater(output[0].bbox[0], 0.0)
        self.assertEqual(tracker.diagnostics().high_confidence_matches, 1)
        self.assertEqual(tracker.diagnostics().low_confidence_matches, 0)

    def test_low_scores_maintain_confirmed_tracks_but_do_not_confirm_tentative_tracks(self):
        tracker = self.tracker(min_hits=2)
        tracker.update(0.0, BOX, scores=[0.9])
        tentative = tracker.update(0.125, BOX, scores=[0.3])[0]
        self.assertEqual(tentative.hits, 1)
        self.assertFalse(tentative.observed)
        self.assertFalse(tentative.confirmed)
        confirmed = tracker.update(0.25, BOX, scores=[0.6])[0]
        self.assertTrue(confirmed.confirmed)
        maintained = tracker.update(0.375, BOX, scores=[0.3])[0]
        self.assertEqual(maintained.id, confirmed.id)
        self.assertEqual(maintained.hits, 3)
        self.assertTrue(maintained.observed)

    def test_lost_snapshot_has_no_implicit_clock_and_high_scores_reactivate(self):
        tracker = self.tracker()
        tracker.update(0.0, BOX)
        self.assertEqual(len(tracker.update(0.25, [])), 1)
        self.assertEqual(tracker.update(0.5, []), [])
        lost = tracker.lost_tracks()
        self.assertEqual([track.id for track in lost], [1])
        self.assertEqual(lost[0].age_s, 0.5)
        self.assertFalse(lost[0].observed)
        self.assertEqual(tracker.lost_tracks(), lost)
        self.assertEqual(tracker.diagnostics().lost_track_ids, (1,))
        self.assertEqual(tracker.update(0.625, BOX, scores=[0.3]), [])
        self.assertEqual(tracker.diagnostics().low_confidence_matches, 0)
        returned = tracker.update(1.0, BOX, scores=[0.6])[0]
        self.assertEqual(returned.id, 1)
        self.assertTrue(returned.observed)
        self.assertEqual(tracker.diagnostics().reactivated_track_ids, (1,))
        self.assertEqual(tracker.lost_tracks(), [])
        self.assertEqual(lost[0].age_s, 0.5)  # The old Python snapshot stays unchanged.

    def test_expired_or_tentative_tracks_get_new_ids(self):
        for min_hits, timestamp in [(1, 1.125), (2, 0.375)]:
            with self.subTest(min_hits=min_hits):
                tracker = self.tracker(min_hits=min_hits)
                tracker.update(0.0, BOX)
                returned = tracker.update(timestamp, BOX)[0]
                self.assertEqual(returned.id, 2)
                self.assertEqual(tracker.diagnostics().expired_track_ids, (1,))
                self.assertEqual(tracker.diagnostics().reactivated_track_ids, ())

    def test_active_track_has_priority_when_lost_track_is_closer(self):
        tracker = self.tracker(max_age_s=0.125)
        right = [[2.0, 0.0, 12.0, 10.0]]
        tracker.update(0.0, BOX + right)
        tracker.update(0.125, right)
        returned = tracker.update(0.25, BOX)
        self.assertEqual([track.id for track in returned], [2])
        self.assertTrue(returned[0].observed)
        self.assertEqual([track.id for track in tracker.lost_tracks()], [1])
        self.assertEqual(tracker.diagnostics().reactivated_track_ids, ())

    def test_iou_class_and_motion_gates_constrain_reactivation(self):
        for gate in ("class", "iou", "motion"):
            with self.subTest(gate=gate):
                stage = replace(TwoStageConfig(), min_reactivation_iou=0.8 if gate == "iou" else 0.1)
                tracker = self.tracker(
                    max_age_s=0.125, two_stage=stage,
                    max_mahalanobis_squared=0.001 if gate == "motion" else 16.0,
                )
                tracker.update(0.0, BOX, class_ids=[1])
                candidate = BOX if gate == "class" else [[3.0, 0.0, 13.0, 10.0]]
                output = tracker.update(0.25, candidate, class_ids=[2 if gate == "class" else 1])
                self.assertEqual([track.id for track in output], [2])
                self.assertEqual([track.id for track in tracker.lost_tracks()], [1])
                self.assertEqual(tracker.diagnostics().reactivated_track_ids, ())

    def test_capacity_or_invalid_ignored_input_preserves_lost_pool_and_diagnostics(self):
        tracker = self.tracker(max_tracks=1)
        tracker.update(0.0, BOX)
        tracker.update(0.5, [])
        lost, diagnostics = tracker.lost_tracks(), tracker.diagnostics()
        failures = [
            ([[1000.0, 0.0, 1010.0, 10.0]], {"scores": [0.9]}),
            ([[math.nan, 0.0, 10.0, 10.0]], {"scores": [0.0]}),
            (BOX, {"scores": [0.0], "class_ids": [True]}),
            (BOX, {"scores": [math.nan]}),
        ]
        for boxes, options in failures:
            with self.subTest(options=options):
                with self.assertRaises(ValueError):
                    tracker.update(0.625, boxes, **options)
                self.assertEqual(tracker.lost_tracks(), lost)
                self.assertEqual(tracker.diagnostics(), diagnostics)
        self.assertEqual(tracker.update(0.625, BOX)[0].id, 1)

    def test_diagnostics_are_immutable_snapshots_and_reset_preserves_mode(self):
        tracker = self.tracker()
        self.assertEqual(tracker.diagnostics(), AssociationDiagnostics())
        tracker.update(0.0, BOX)
        old = tracker.diagnostics()
        self.assertIsInstance(old.new_track_ids, tuple)
        with self.assertRaises(FrozenInstanceError):
            old.high_confidence_matches = 42
        tracker.update(0.125, BOX)
        self.assertEqual(old.new_track_ids, (1,))
        self.assertEqual(old.high_confidence_matches, 0)
        tracker.reset()
        self.assertEqual(tracker.diagnostics(), AssociationDiagnostics())
        self.assertEqual(tracker.lost_tracks(), [])
        self.assertEqual(tracker.update(0.0, BOX, scores=[0.2]), [])
        self.assertEqual(tracker.update(0.125, BOX)[0].id, 1)

    def test_default_mode_still_treats_confidence_as_metadata(self):
        implicit, explicit = MultiObjectTracker(), MultiObjectTracker(two_stage=None)
        for timestamp, boxes, scores in [(0.0, BOX, [0.0]), (0.25, BOX, [0.01]), (2.0, BOX, [0.1])]:
            self.assertEqual(implicit.update(timestamp, boxes, scores=scores),
                             explicit.update(timestamp, boxes, scores=scores))
        self.assertEqual(implicit.lost_tracks(), [])
        self.assertEqual(implicit.diagnostics().expired_track_ids, (1,))
        self.assertEqual(implicit.diagnostics().new_track_ids, (2,))

    def test_two_stage_configuration_is_validated(self):
        for name in ("low_confidence_threshold", "high_confidence_threshold",
                     "new_track_threshold", "min_reactivation_iou"):
            for value in (-0.1, 1.1, math.nan, math.inf):
                with self.subTest(name=name, value=value):
                    with self.assertRaises(ValueError):
                        self.tracker(two_stage=replace(TwoStageConfig(), **{name: value}))
        for stage in (
            replace(TwoStageConfig(), low_confidence_threshold=0.8),
            replace(TwoStageConfig(), high_confidence_threshold=0.8),
            replace(TwoStageConfig(), max_lost_age_s=0.1),
            replace(TwoStageConfig(), max_lost_age_s=math.nan),
            replace(TwoStageConfig(), max_lost_age_s=math.inf),
        ):
            with self.assertRaises(ValueError):
                self.tracker(two_stage=stage)
        with self.assertRaises(TypeError):
            self.tracker(two_stage={"low_confidence_threshold": 0.1})
        equal = self.tracker(two_stage=TwoStageConfig(0.5, 0.5, 0.5, 1.0, 0.1))
        self.assertEqual(equal.update(0.0, BOX, scores=[0.5])[0].id, 1)

    def test_ignored_large_frame_remains_bounded_and_every_row_is_validated(self):
        tracker = self.tracker(max_detections=1024)
        self.assertEqual(tracker.update(0.0, BOX * 1024, scores=[0.0] * 1024), [])
        diagnostic = tracker.diagnostics()
        self.assertEqual(diagnostic.ignored_detections, 1024)
        with self.assertRaisesRegex(ValueError, "detections capacity"):
            tracker.update(0.125, BOX * 1025, scores=[0.0] * 1025)
        with self.assertRaises(ValueError):
            tracker.update(0.125, BOX * 1023 + [[0.0, 0.0, math.nan, 10.0]], scores=[0.0] * 1024)
        self.assertEqual(tracker.diagnostics(), diagnostic)
        self.assertEqual(tracker.update(0.125, BOX)[0].id, 1)

    def test_same_input_fixture_reduces_clutter_births_and_retains_target_identity(self):
        report = example.report()
        scene = report["scenes"]["weak_detections_clutter_and_occlusion"]
        baseline, candidate = scene["single_stage"], scene["two_stage"]
        self.assertEqual(baseline["counts"]["input_detections"], candidate["counts"]["input_detections"])
        self.assertEqual(baseline["counts"]["tracks_created"], 5)
        self.assertEqual(candidate["counts"]["tracks_created"], 1)
        self.assertEqual(baseline["counts"]["unreferenced_observed_track_rows"], 150)
        self.assertEqual(candidate["counts"]["unreferenced_observed_track_rows"], 0)
        self.assertEqual(candidate["counts"]["low_confidence_matches"], 10)
        self.assertEqual(candidate["counts"]["reactivations"], 1)
        self.assertEqual(baseline["reference_identity_summary"]["distinct_ids_per_reference"], {"target": 2})
        self.assertEqual(candidate["reference_identity_summary"]["distinct_ids_per_reference"], {"target": 1})
        self.assertEqual(baseline["reference_identity_summary"]["total_observed_id_changes"], 1)
        self.assertEqual(candidate["reference_identity_summary"]["total_observed_id_changes"], 0)
        for result in (baseline, candidate):
            self.assertEqual(result["reference_identity_summary"]["unambiguously_scored_rows"], 40)
            self.assertEqual(result["reference_identity_summary"]["ambiguous_or_unmatched_rows"], 0)
        crossing = report["scenes"]["two_crossing_pairs"]
        for mode in ("single_stage", "two_stage"):
            self.assertGreater(crossing[mode]["reference_identity_summary"]["ambiguous_or_unmatched_rows"], 0)
            self.assertEqual(crossing[mode]["counts"]["tracks_created"], 4)

    def test_multiple_crossings_are_deterministic_and_reference_labels_do_not_drive_tracking(self):
        frames = example.crossing_frames()
        first = example.evaluate(frames, two_stage=example.TWO_STAGE)
        self.assertEqual(example.evaluate(frames, two_stage=example.TWO_STAGE), first)
        unlabeled = [replace(frame, detections=tuple(replace(d, reference_id=None) for d in frame.detections))
                     for frame in frames]
        self.assertEqual(example.input_fingerprint(frames), example.input_fingerprint(unlabeled))
        without_labels = example.evaluate(unlabeled, two_stage=example.TWO_STAGE)
        for name, value in first["counts"].items():
            if name != "unreferenced_observed_track_rows":
                self.assertEqual(without_labels["counts"][name], value, name)
        self.assertEqual(without_labels["reference_identity_summary"]["reference_detection_rows"], 0)


if __name__ == "__main__":
    unittest.main()
