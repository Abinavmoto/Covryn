"""History updates see one frame at a time. These examples need no images."""

import unittest

import numpy as np

from .policy import History, PRIMARY


def row(identity=1, height=100, x=40, score=.8, y=100):
    b = (x - 20, y - height / 2, x + 20, y + height / 2)
    return [1, identity, *b, 1, score, *b, 1]


def update(policy, *rows):
    a = np.array(rows, dtype=float).reshape(-1, 13)
    a.flags.writeable = False
    return policy.update(a)


def walk():
    policy = History()
    for step in range(8):
        update(policy, row(x=40 + 3 * step))
    return policy


class HistoryTests(unittest.TestCase):
    def test_motion_and_half_size_recovery_with_frozen_past(self):
        policy = walk()
        reports = update(policy, row(height=80, x=64, score=.2))
        before = reports[PRIMARY][1].copy()
        np.testing.assert_array_equal(before, [[44, 55, 84, 145]])
        np.testing.assert_array_equal(reports["merged"][1], [[44, 60, 84, 140]])
        update(policy, row(height=70, x=90))
        np.testing.assert_array_equal(reports[PRIMARY][1], before)

    def test_displaced_new_too_short_strong_or_gap_keeps_source_boxes(self):
        for item in [row(x=70, height=80, score=.2), row(2, x=64, height=80, score=.2),
                     row(x=64, height=65, score=.2), row(x=64, height=80, score=.25)]:
            out = update(walk(), item)
            np.testing.assert_array_equal(out[PRIMARY][1], out["merged"][1])
        policy = walk()
        self.assertEqual(update(policy)[PRIMARY][1].shape, (0, 4))
        out = update(policy, row(height=80, x=64, score=.2))
        np.testing.assert_array_equal(out[PRIMARY][1], out["merged"][1])

    def test_competing_box_blocks_growth_in_either_order(self):
        a, b = row(x=64, height=80, score=.2), row(2, x=66)
        for order in [(a, b), (b, a)]:
            out = update(walk(), *order)
            np.testing.assert_array_equal(out[PRIMARY][1], out["merged"][1])
            self.assertFalse(np.array_equal(out["size"][1], out["merged"][1]))

    def test_height_jump_alone_or_overlap_alone_is_insufficient(self):
        for strong, other, keep in [(.9, 41, False), (.5, 41, True), (.9, 300, True)]:
            policy = History()
            update(policy, row(height=100))
            update(policy)
            result = update(policy, row(height=135, score=.5), row(2, score=strong, x=other))
            self.assertEqual(result[PRIMARY][0].tolist(), [keep, True])
            self.assertEqual(result["merged"][0].tolist(), [True, True])
        out = update(walk(), row(x=64, score=.25), row(2, x=64))
        self.assertTrue(out[PRIMARY][0].all())

    def test_streak_resets_and_does_not_delay_primary(self):
        policy = History()
        out = [update(policy, row(score=s)) for s in (.8, .8, .8, .5, .9)]
        self.assertEqual([bool(v["streak"][0][0]) for v in out], [False, False, True, False, False])
        self.assertTrue(all(v[PRIMARY][0][0] for v in out))

    def test_reject_duplicate_ids_and_unobserved_boxes(self):
        with self.assertRaises(ValueError):
            update(History(), row(), row())
        bad = row()
        bad[6] = 0
        with self.assertRaises(ValueError):
            update(History(), bad)
