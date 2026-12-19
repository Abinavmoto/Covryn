"""Score-only checks with no detector, videos or ground-truth data."""

import unittest

import numpy as np

from .boost import Boost


def snapshot(k=1, x=0., confirmed=True, observed=True):
    return dict(id=k, box=(x, 0., x+20., 40.), confirmed=confirmed,
                observed=observed, confidence=.85)


def inputs(scores=(.40,), x=0.):
    rows = np.asarray([[x, 0., x+20., 40., s] for s in scores], dtype=float).reshape(-1, 5)
    rows.flags.writeable = False
    return rows


def warm(previous=None):
    tracks = [snapshot()] if previous is None else previous
    live = Boost()
    for _ in range(7):
        live.update(inputs((.85,)), tracks)
    return live


class BoostTests(unittest.TestCase):
    def test_promote_a_clear_return_without_mutation(self):
        method = warm()
        weak = inputs()
        before = weak.copy()
        scores = method.update(weak, [snapshot(observed=False)])
        np.testing.assert_array_equal(weak, before)
        np.testing.assert_array_equal(scores, [.5])
        self.assertEqual(method.targets, {0: 1})
        self.assertEqual(method.update(inputs(()), []).shape, (0,))
        self.assertEqual(method.targets, {})

    def test_no_unconfirmed_or_expired_promotions(self):
        weak = inputs()
        np.testing.assert_array_equal(Boost().update(weak, []), [.4])
        tentative = snapshot(confirmed=False, observed=False)
        np.testing.assert_array_equal(warm().update(weak, [tentative]), [.4])
        live = warm()
        for _ in range(2):
            live.update(inputs(()), [snapshot(observed=False)])
        np.testing.assert_array_equal(live.update(weak, [snapshot(observed=False)]), [.4])

    def test_ambiguity_and_strong_alternatives_block_boost(self):
        collision = [snapshot(observed=False), snapshot(k=2, observed=False)]
        live = warm([snapshot(), snapshot(k=2)])
        np.testing.assert_array_equal(live.update(inputs(), collision), [.4])
        for scores in ((.40, .40), (.40, .79), (.09,)):
            after = warm().update(inputs(scores), [snapshot(observed=False)])
            np.testing.assert_array_equal(after, scores)
        far = inputs(x=200.)
        np.testing.assert_array_equal(warm().update(far, [snapshot(observed=False)]), [.4])

    def test_gap_only_does_not_perturb_active_tracks(self):
        method = Boost(gap_only=True)
        for _ in range(7):
            method.update(inputs((.8,)), [snapshot()])
        np.testing.assert_array_equal(method.update(inputs(), [snapshot()]), [.4])
        np.testing.assert_array_equal(method.update(inputs(), [snapshot(observed=False)]), [.5])
        self.assertEqual(method.targets, {0: 1})

    def test_ordering_and_memory_reset(self):
        two = [snapshot(), snapshot(k=2, x=300.)]
        left, right = warm(two), warm(two[::-1])
        detections = np.vstack((inputs(), inputs((.85,), x=300.)))
        np.testing.assert_array_equal(left.update(detections, two),
                                      right.update(detections[::-1], two[::-1])[::-1])
        np.testing.assert_array_equal(left.update(inputs(), []), [.4])
        self.assertFalse(left.targets)
        np.testing.assert_array_equal(left.update(inputs(), [snapshot()]), [.4])

    def test_invalid_inputs_rejected(self):
        for bad in (np.zeros((2, 4)), inputs((np.nan,)), inputs((1.01,)), np.zeros((1, 5))):
            with self.assertRaises(ValueError):
                Boost().update(bad, [])
