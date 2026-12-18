"""Boundary and discontinuity checks for the confidence history rule."""
import unittest

import numpy as np

from .policy import Confirmation


def observations(*ids, score=.4, width=20.):
    rows = np.zeros((len(ids), 13))
    rows[:, 1] = ids
    rows[:, 4:6] = [width, 100.]
    rows[:, 6] = 1
    rows[:, 7] = score
    rows[:, 8:12] = rows[:, 2:6]
    return rows


class FollowupTests(unittest.TestCase):
    def test_confirmation_evidence_expires_and_resets_on_missing_id(self):
        test = Confirmation()
        for _ in range(7):
            self.assertTrue(test.update(observations(1, 2)).all())
        np.testing.assert_array_equal(test.update(observations(2, 1, 3)), [False, False, True])
        test.update(observations(2, 3))
        np.testing.assert_array_equal(test.update(observations(1, 2)), [True, False])
        test.update(observations())
        self.assertTrue(test.update(observations(1, 2)).all())

    def test_boundaries_are_inclusive_for_retaining_reports(self):
        test = Confirmation()
        for _ in range(8):
            self.assertTrue(test.update(observations(1, width=25.))[0])
        self.assertTrue(test.update(observations(1, score=.55))[0])
        for _ in range(7):
            self.assertTrue(test.update(observations(1))[0])
        self.assertFalse(test.update(observations(1))[0])

    def test_future_evidence_cannot_change_returned_array(self):
        test = Confirmation()
        rows = observations(7)
        rows.flags.writeable = False
        reports = [test.update(rows) for _ in range(8)]
        for _ in range(8):
            test.update(observations(7, score=.95))
        self.assertEqual([bool(r[0]) for r in reports], [True] * 7 + [False])
