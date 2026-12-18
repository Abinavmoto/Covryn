"""Tests use synthetic observations without footage or labels."""
import unittest

import numpy as np

from .confidence import Confidence


def cases():
    rows = np.array([
        [10, 1, 62, 0, 78, 100, 1, .18, 60, 0, 76, 100, 12],
        [10, 2, 40, 0, 70, 100, 1, .88, 40, 0, 70, 100, 16],
        [10, 3, 68, 0, 100, 100, 1, .91, 68, 0, 100, 100, 32],
    ])
    det = rows[:, [0, 8, 9, 10, 11, 7]].copy()
    rows.flags.writeable = det.flags.writeable = False
    return rows, det


class ConfidenceTests(unittest.TestCase):
    def test_empty_frame_resets_history(self):
        rows, det = cases()
        policy = Confidence()
        for _ in range(7):
            self.assertTrue(policy.update(rows, det).all())
        report = policy.update(rows, det)
        np.testing.assert_array_equal(report, [False, True, True])
        empty = policy.update(rows[:0], det[:0])
        self.assertEqual((empty.shape, empty.dtype), ((0,), np.dtype(bool)))
        self.assertTrue(policy.update(rows, det).all())
        np.testing.assert_array_equal(report, [False, True, True])

    def test_permutation_and_gaps_per_id(self):
        rows, det = cases()
        policy = Confidence()
        for _ in range(7):
            policy.update(rows, det)
        np.testing.assert_array_equal(policy.update(rows[::-1], det), [True, True, False])
        policy.update(rows[1:], det)
        self.assertTrue(policy.update(rows, det).all())
