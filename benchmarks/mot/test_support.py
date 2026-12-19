"""Causal output policy checks using synthetic tracks and detection rows."""

from types import SimpleNamespace
import unittest

from .support import Support


BOX = (30, 30, 60, 70)


def shift(dx):
    return (30 + dx, 30, 60 + dx, 70)


def step(policy, *, box=BOX, measurement=BOX, score=0.95, confirmed=True,
         other=None, extra=()):
    """A missing measurement supplies an unobserved track. Extra rows are unassigned."""
    tracks = [SimpleNamespace(id=1, bbox=box, confirmed=confirmed,
                              observed=measurement is not None, confidence=score)]
    if other is not None:
        tracks.append(SimpleNamespace(id=2, bbox=other, confirmed=True, observed=False))
    rows, links = list(extra), []
    if measurement is not None:
        links.append(SimpleNamespace(track_id=1, detection_index=len(rows)))
        rows.append(measurement)
    return policy.update(tracks, links, rows)


class SupportTests(unittest.TestCase):
    def test_weak_displacement_needs_three_consecutive_scores(self):
        policy = Support(100, 100, 30, scored=True)
        for _ in range(2):
            self.assertIn(1, step(policy, score=0.25).observed)
        out = step(policy, score=0.25, measurement=shift(11))
        self.assertEqual(out.withheld, {1: "weak_and_displaced"})
        self.assertEqual((out.observed, out.predicted), ({}, {}))
        policy.update([], [], [])
        self.assertIn(1, step(policy, score=0.25, measurement=shift(11)).observed)

    def test_strict_score_and_overlap_boundaries(self):
        for a, b, c, dx, suppress in (
            (0.75, 0.25, 0.25, 11, True),   # mean below 0.5
            (0.75, 0.50, 0.25, 11, False),  # exactly 1.5 total
            (0.25, 0.25, 0.50, 11, False),  # current score exactly 0.5
            (0.25, 0.25, 0.25, 10, False),  # IoU exactly 0.5
        ):
            with self.subTest(a=a, b=b, c=c, dx=dx):
                policy = Support(100, 100, 30, scored=True)
                step(policy, score=a)
                step(policy, score=b)
                out = step(policy, score=c, measurement=shift(dx), extra=[BOX])
                self.assertEqual(1 in out.withheld, suppress)

    def test_correction_requires_three_consecutive_isolated_updates(self):
        policy = Support(100, 100, 30, scored=True)

        def observe():
            return step(policy, measurement=shift(4)).observed[1]

        self.assertEqual([observe(), observe(), observe()], [BOX, BOX, shift(1)])
        crossing = [SimpleNamespace(id=i, bbox=BOX, confirmed=True, observed=True,
                                    confidence=0.95) for i in (1, 2)]
        links = [SimpleNamespace(track_id=i, detection_index=i - 1) for i in (1, 2)]
        out = policy.update(crossing, links, [shift(4), BOX])
        self.assertEqual(out.observed, {1: BOX, 2: BOX})
        self.assertEqual(observe(), BOX)
        policy.update([], [], [])
        self.assertEqual(observe(), BOX)
        self.assertEqual(step(policy, confirmed=False).observed, {})
        self.assertEqual(observe(), BOX)

    def test_only_one_unobserved_frame_can_be_predicted(self):
        for hits in (2, 3):
            policy = Support(100, 100, 30, scored=True)
            for _ in range(hits):
                self.assertEqual(step(policy).observed, {1: BOX})
            out = step(policy, measurement=None)
            self.assertEqual(out.predicted, {1: BOX} if hits == 3 else {})
            self.assertEqual((out.observed, out.withheld), ({}, {}))
            self.assertEqual(step(policy, measurement=None).predicted, {})

    def test_prediction_requires_interior_stability_and_no_competitors(self):
        for dx, kwargs, allowed in (
            (-27, {}, True),                    # exactly 10% horizontal margin
            (-28, {}, False),
            (0, {"extra": [shift(29)]}, False),  # unassigned raw detection
            (0, {"other": shift(29)}, False),    # another confirmed prediction
            (0, {"other": shift(30)}, True),     # edge contact only
            (0, {"confirmed": False}, False),
        ):
            with self.subTest(dx=dx, kwargs=kwargs):
                policy = Support(100, 100, 30, scored=True)
                for _ in range(3):
                    step(policy, box=shift(dx), measurement=shift(dx))
                out = step(policy, box=shift(dx), measurement=None, **kwargs)
                self.assertEqual(1 in out.predicted, allowed)
        policy = Support(100, 100, 30, scored=True)
        for dx in (5, 0, 0):
            step(policy, measurement=shift(dx))
        self.assertEqual(step(policy, measurement=None).predicted, {})

    def test_unscored_requires_a_recent_single_frame_gap(self):
        for gap, hits, allowed in ((0, 3, False), (2, 3, False), (1, 2, False),
                                   (1, 3, True), (1, 4, False)):
            with self.subTest(gap=gap, hits=hits):
                policy = Support(100, 100, 3, scored=False)
                step(policy)
                for _ in range(gap):
                    policy.update([], [], [])
                for _ in range(hits):
                    step(policy)
                out = step(policy, measurement=None)
                self.assertEqual(1 in out.predicted, allowed)

    def test_unscored_sliver_requires_both_size_and_edge_proximity(self):
        for x, width, suppress in ((1, 3, True), (2, 3, False), (1, 4, False), (96, 3, True)):
            policy = Support(100, 100, 30, scored=False)
            box = (x, 20, x + width, 50)
            out = step(policy, measurement=box, box=box)
            self.assertEqual(out.withheld, {1: "edge_sliver"} if suppress else {})
            self.assertEqual(out.predicted, {})

    def test_different_futures_cannot_mutate_prefix(self):
        def replay(suffix):
            policy = Support(100, 100, 30, scored=True)
            box = list(BOX)
            outputs = [step(policy, box=box, measurement=box) for _ in range(3)]
            outputs.append(step(policy, box=box, measurement=None))
            box[0] = 0
            for m in suffix:
                step(policy, measurement=m)
            return outputs

        prefix = replay([])
        self.assertEqual(prefix[0].observed, {1: BOX})
        self.assertEqual(prefix[-1].predicted, {1: BOX})
        self.assertEqual(prefix, replay([None, None]))
        self.assertEqual(prefix, replay([shift(5), BOX]))
