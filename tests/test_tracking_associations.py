"""Assignment policy and exact detector-row provenance at the public API."""

from dataclasses import FrozenInstanceError
import math
import unittest

from covryn import DetectionAssociation, MultiObjectTracker, TwoStageConfig
from filterpy_rust import DetectionAssociation as LegacyAssociation


def box(cx):
    return [cx - 5.0, -10.0, cx + 5.0, 10.0]


class TrackingAssociationTests(unittest.TestCase):
    def test_likelihood_avoids_the_stale_track_fixture_in_both_modes(self):
        for stage in (None, TwoStageConfig()):
            with self.subTest(two_stage=stage):
                outputs = {}
                for metric in ("mahalanobis", "gaussian_likelihood"):
                    tracker = MultiObjectTracker(two_stage=stage, association_metric=metric)
                    tracker.update(0.0, [box(3.0), box(0.0)])
                    for step in range(1, 9):
                        tracker.update(step / 10, [box(0.0)])
                    tracker.update(0.9, [box(1.0)])
                    outputs[metric] = tracker.associations()[0].track_id
                self.assertEqual(outputs, {"mahalanobis": 1, "gaussian_likelihood": 2})

    def test_likelihood_can_prefer_the_wrong_track_when_stale_object_returns(self):
        outputs = {}
        for metric in ("mahalanobis", "gaussian_likelihood"):
            tracker = MultiObjectTracker(association_metric=metric)
            tracker.update(0.0, [box(3.0), box(0.0)])
            for step in range(1, 9):
                tracker.update(step / 10, [box(0.0)])
            tracker.update(0.9, [box(3.0)])
            outputs[metric] = tracker.associations()[0].track_id
        # This observation is deliberately labelled as the returning ID1.
        # The two objectives cannot disambiguate physical identity from boxes.
        self.assertEqual(outputs, {"mahalanobis": 1, "gaussian_likelihood": 2})

    def test_mapping_uses_original_rows_and_reports_every_stage(self):
        tracker = MultiObjectTracker(
            min_hits=1, max_age_s=0.2,
            two_stage=TwoStageConfig(max_lost_age_s=1.0),
            association_metric="gaussian_likelihood",
        )
        tracker.update(0.0, [box(0.0), box(100.0)])
        first = tracker.associations()
        self.assertEqual(first, (
            DetectionAssociation(0, 1, "birth"),
            DetectionAssociation(1, 2, "birth"),
        ))
        tracks = tracker.update(0.1, [box(101.0), box(1.0)], scores=[0.35, 0.95])
        self.assertEqual([t.id for t in tracks], [1, 2])
        self.assertEqual(tracker.associations(), (
            DetectionAssociation(0, 2, "low_confidence"),
            DetectionAssociation(1, 1, "high_confidence"),
        ))
        # Filtering moves the output, so reconstructing the relation from box
        # equality would lose this correspondence.
        self.assertNotEqual(tracks[1].bbox, tuple(box(101.0)))
        self.assertEqual(tracker.update(0.4, []), [])
        self.assertEqual(tracker.associations(), ())
        tracker.update(0.5, [box(500.0), box(101.0), box(1000.0)], scores=[0.01, 0.9, 0.9])
        self.assertEqual(tracker.associations(), (
            DetectionAssociation(1, 2, "reactivation"),
            DetectionAssociation(2, 3, "birth"),
        ))
        self.assertEqual(first[0], DetectionAssociation(0, 1, "birth"))
        self.assertIs(DetectionAssociation, LegacyAssociation)
        with self.assertRaises(FrozenInstanceError):
            first[0].track_id = 999

    def test_duplicate_boxes_have_distinct_exact_birth_assignments(self):
        tracker = MultiObjectTracker()
        tracker.update(0.0, [box(0.0), box(0.0)])
        self.assertEqual(tracker.associations(), (
            DetectionAssociation(0, 1, "birth"),
            DetectionAssociation(1, 2, "birth"),
        ))

    def test_failed_frames_preserve_records_and_successful_empty_frames_clear(self):
        for metric in ("mahalanobis", "gaussian_likelihood"):
            with self.subTest(metric=metric):
                tracker = MultiObjectTracker(max_tracks=2, association_metric=metric)
                self.assertEqual(tracker.associations(), ())
                tracker.update(0.0, [box(0.0), box(100.0)])
                previous = tracker.associations()
                for timestamp, boxes in (
                    (0.0, []),
                    (0.1, [[math.nan, 0.0, 10.0, 20.0]]),
                    (0.1, [box(101.0), box(1000.0)]),
                ):
                    with self.assertRaises(ValueError):
                        tracker.update(timestamp, boxes)
                    self.assertEqual(tracker.associations(), previous)
                tracks = tracker.update(0.1, [box(101.0)])
                self.assertEqual(tracker.associations(), (DetectionAssociation(0, 2, "single_stage"),))
                self.assertEqual({a.track_id for a in tracker.associations()},
                                 {t.id for t in tracks if t.observed})
                tracker.update(0.2, [])
                self.assertEqual(tracker.associations(), ())
                tracker.reset()
                self.assertEqual(tracker.associations(), ())
                tracker.update(0.0, [box(0.0)])
                self.assertEqual(tracker.associations(), (DetectionAssociation(0, 1, "birth"),))

    def test_default_metric_matches_explicit_mahalanobis(self):
        default = MultiObjectTracker(two_stage=TwoStageConfig())
        explicit = MultiObjectTracker(two_stage=TwoStageConfig(), association_metric="mahalanobis")
        frames = [
            (0.0, [box(0.0), box(100.0)], [0.9, 0.9]),
            (0.1, [box(101.0), box(1.0)], [0.9, 0.9]),
            (0.4, [box(2.0)], [0.3]),
            (1.5, [], []),
            (1.6, [box(101.0)], [0.9]),
        ]
        for timestamp, boxes, scores in frames:
            self.assertEqual(default.update(timestamp, boxes, scores=scores),
                             explicit.update(timestamp, boxes, scores=scores))
            self.assertEqual(default.diagnostics(), explicit.diagnostics())
            self.assertEqual(default.lost_tracks(), explicit.lost_tracks())
            self.assertEqual(default.associations(), explicit.associations())

    def test_invalid_metric_is_rejected_at_both_boundaries(self):
        from filterpy_rust import _core
        for metric in ("", "NIS", "GaussianLikelihood"):
            with self.subTest(metric=metric):
                with self.assertRaises(ValueError):
                    MultiObjectTracker(association_metric=metric)
                with self.assertRaises(ValueError):
                    _core._MultiObjectTracker(association_metric=metric)
        for metric in (None, True, 1, object()):
            with self.assertRaises(TypeError):
                MultiObjectTracker(association_metric=metric)


if __name__ == "__main__":
    unittest.main()
