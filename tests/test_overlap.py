"""Opt-in overlap matching through the installed Python API."""

import math
import unittest

from covryn import DetectionAssociation, MultiObjectTracker, OverlapConfig, TwoStageConfig


def box(x):
    return [x, 0, x + 12, 12]


def tracker(**overrides):
    # Keep the motion gate wide enough to admit even the disjoint test box.
    settings = dict(min_hits=1, two_stage=TwoStageConfig(), overlap=OverlapConfig(),
                    measurement_variance=100.0)
    settings.update(overrides)
    return MultiObjectTracker(**settings)


class OverlapTests(unittest.TestCase):
    def test_video_factory_accepts_pixel_dimensions_and_real_frame_rates(self):
        for width, height, fps in [(0, 320, 30), (480, 2**32, 30), (480, False, 30),
                                   (1.5, 320, 30), (480, 320, True), (480, 320, "30")]:
            with self.subTest(width=width, height=height, fps=fps), self.assertRaises(ValueError):
                MultiObjectTracker.for_video(width=width, height=height, fps=fps)
        t = MultiObjectTracker.for_video(width=640, height=480, fps=14.0)
        self.assertEqual(t.update(0, [box(10)], scores=[0.59]), [])
        t.update(1/14, [box(10)], scores=[0.6])
        track, = t.update(2/14, [box(11)], scores=[0.5])
        self.assertTrue(track.confirmed)
        self.assertEqual(t.associations(), (DetectionAssociation(0, 1, "high_confidence"),))
        with self.assertRaises(ValueError):
            t.update(3/14, [box(11)] * 257)
        track, = t.update(3/14, [box(12)], scores=[0.4])
        self.assertTrue(track.observed)
        self.assertEqual(t.associations(), (DetectionAssociation(0, 1, "low_confidence"),))

    def test_configuration_and_incompatible_modes(self):
        self.assertEqual(OverlapConfig(), OverlapConfig(
            high_min_iou=0.2, low_min_iou=0.5, weight_by_confidence=True))
        with self.assertRaises(ValueError):
            tracker(two_stage=None)
        with self.assertRaises(ValueError):
            tracker(association_metric="gaussian_likelihood")
        with self.assertRaises(TypeError):
            tracker(overlap={"high_min_iou": 0.2})
        for flag in (0, 1, None, "false"):
            with self.subTest(flag=flag), self.assertRaises(TypeError):
                tracker(overlap=OverlapConfig(weight_by_confidence=flag))
        for field in ("high_min_iou", "low_min_iou"):
            for value in (-0.01, 1.01, math.inf, math.nan):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    tracker(overlap=OverlapConfig(**{field: value}))
            with self.subTest(field=field), self.assertRaises(TypeError):
                tracker(overlap=OverlapConfig(**{field: object()}))
            for limit in (0.0, 1.0):
                tracker(overlap=OverlapConfig(**{field: limit}))

    def test_disjoint_weak_row_is_rejected_only_when_enabled(self):
        args = dict(two_stage=TwoStageConfig(), min_hits=1, measurement_variance=100.0)
        legacy = MultiObjectTracker(**args)
        explicit = MultiObjectTracker(**args, overlap=None)
        candidate = MultiObjectTracker(**args, overlap=OverlapConfig())
        for t in (legacy, explicit, candidate):
            t.update(0.0, [box(0)])
        weak = dict(scores=[0.35])
        baseline = legacy.update(0.1, [box(13)], **weak)
        self.assertEqual(baseline, explicit.update(0.1, [box(13)], **weak))
        self.assertEqual(legacy.associations(), explicit.associations())
        self.assertTrue(baseline[0].observed)
        predicted, = candidate.update(0.1, [box(13)], **weak)
        self.assertFalse(predicted.observed)
        self.assertEqual(predicted.hits, 1)
        self.assertEqual(candidate.associations(), ())
        self.assertEqual(candidate.diagnostics().suppressed_births, 1)

    def test_original_indices_and_unweighted_weak_stage(self):
        t = tracker()
        t.update(0.0, [box(0), box(50)])
        # Both score thresholds are inclusive. The exact weak match on ID 1
        # cannot steal it from the high stage. A 0.1 score can maintain ID 2.
        t.update(0.1, [box(0), box(50), box(0), box(3), box(100)],
                 scores=[0.099, 0.1, 0.5, 0.6, 0.7])
        self.assertEqual(t.associations(), (
            DetectionAssociation(1, 2, "low_confidence"),
            DetectionAssociation(3, 1, "high_confidence"),
            DetectionAssociation(4, 3, "birth"),
        ))
        self.assertEqual(t.diagnostics().ignored_detections, 1)

    def test_high_stage_weights_both_ranking_and_acceptance(self):
        for weighted, winner, accepted in ((True, 1, False), (False, 0, True)):
            with self.subTest(weighted=weighted):
                t = tracker(overlap=OverlapConfig(weight_by_confidence=weighted),
                            two_stage=TwoStageConfig(new_track_threshold=1.0))
                t.update(0.0, [box(0)])
                # IoUs 1 and 11/13 favor row 0. Multiplying by score favors row 1.
                t.update(0.1, [box(0), box(1)], scores=[0.6, 0.9])
                self.assertEqual(t.associations(), (DetectionAssociation(winner, 1, "high_confidence"),))
                t.reset()
                t.update(0.0, [box(0)])
                # 5/19 > 0.2, but 0.6 * 5/19 < 0.2.
                track, = t.update(0.1, [box(7)], scores=[0.6])
                self.assertEqual(track.observed, accepted)

    def test_zero_surplus_is_unmatched_and_the_two_floors_are_independent(self):
        for score, expected in ((0.625, False), (0.626, True)):
            with self.subTest(score=score):
                t = tracker(overlap=OverlapConfig(high_min_iou=0.625))
                t.update(0.0, [box(0)])
                track, = t.update(0.1, [box(0)], scores=[score])
                self.assertEqual(track.observed, expected)
        # IoU 7/17 is below the default weak floor, above 0.4.
        for floor, expected in ((0.5, False), (0.4, True)):
            with self.subTest(floor=floor):
                t = tracker(overlap=OverlapConfig(high_min_iou=0.9, low_min_iou=floor))
                t.update(0.0, [box(0)])
                track, = t.update(0.1, [box(5)], scores=[0.1])
                self.assertEqual(track.observed, expected)

    def test_global_assignment_beats_greedy_pairing(self):
        t = tracker()
        t.update(0.0, [box(0), box(4)])
        # Cross assignment earns 0.6 + 0.6, versus 11/13 + 5/19 for greedy.
        t.update(0.1, [box(1), box(-3)])
        self.assertEqual(t.associations(), (
            DetectionAssociation(0, 2, "high_confidence"),
            DetectionAssociation(1, 1, "high_confidence"),
        ))

    def test_surplus_can_prefer_one_strong_link_to_two_weak_links(self):
        t = tracker(overlap=OverlapConfig(high_min_iou=0.3, weight_by_confidence=False))
        t.update(0.0, [box(0), box(3.5)])
        # The diagonal's second pair falls below the floor. One exact match
        # earns 0.7, more than 2 * (8.5/15.5 - 0.3) for the two alternatives.
        tracks = t.update(0.1, [box(0), box(-3.5)], scores=[0.6, 0.6])
        self.assertEqual(t.associations(), (DetectionAssociation(0, 1, "high_confidence"),))
        self.assertEqual([track.observed for track in tracks], [True, False])

    def test_class_and_motion_gates_still_reject_overlapping_boxes(self):
        for score in (0.35, 0.6):
            with self.subTest(score=score):
                t = tracker(max_mahalanobis_squared=1e-6)
                t.update(0.0, [box(0)], class_ids=[7])
                # Row 0 fails only class compatibility, row 1 only the NIS gate.
                track, = t.update(0.1, [box(0), box(1)], scores=[score, score], class_ids=[8, 7])
                self.assertFalse(track.observed)
                self.assertEqual(t.associations(), ())

    def test_empty_frames_and_reactivation_keep_the_stricter_iou_gate(self):
        t = tracker(max_age_s=0.1, two_stage=TwoStageConfig(min_reactivation_iou=0.9))
        self.assertEqual(t.update(0.0, []), [])
        t.update(0.1, [box(0)])
        self.assertEqual(t.update(0.3, []), [])
        self.assertEqual(t.associations(), ())
        self.assertEqual(t.update(0.4, [box(2), box(0)], scores=[0.6, 0.5]), [])
        self.assertEqual(t.diagnostics().lost_track_ids, (1,))
        t.update(0.5, [box(1), box(0)], scores=[0.01, 0.6])
        self.assertEqual(t.associations(), (DetectionAssociation(1, 1, "reactivation"),))
        self.assertEqual(t.lost_tracks(), [])

    def test_capacity_failure_rolls_back_match_and_allows_same_time_retry(self):
        t, control = tracker(max_tracks=1), tracker(max_tracks=1)
        for instance in (t, control):
            instance.update(0.0, [box(0)])
        previous = t.associations(), t.diagnostics()
        with self.assertRaises(ValueError):
            t.update(0.1, [box(1), box(100)])
        self.assertEqual((t.associations(), t.diagnostics()), previous)
        self.assertEqual(t.update(0.1, [box(2)]), control.update(0.1, [box(2)]))
        self.assertEqual(t.associations(), control.associations())


if __name__ == "__main__":
    unittest.main()
