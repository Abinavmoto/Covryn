"""Synthetic checks for the causal confidence gate."""

import unittest

import numpy as np

from .trust import Trust


def observations(*values):
    return np.asarray([(key, x, 0., x + 12., 20., score, 3) for key, x, score in values],
                      dtype=float).reshape(-1, 7)


class TrustTests(unittest.TestCase):
    def test_only_weaker_overlapping_box_needs_more_evidence(self):
        # A shift of four pixels gives exactly 0.50 IoU for these boxes.
        pair = observations((1, 0, .70), (2, 4, .60))
        pair.flags.writeable = False
        method = Trust()
        np.testing.assert_array_equal(method.update(pair[::-1]), [False, True])
        np.testing.assert_array_equal(method.update(pair), [True, True])
        np.testing.assert_array_equal(Trust().update(pair), [True, False])

    def test_admission_survives_four_misses_but_expires_after_five(self):
        gate = Trust(crowded_only=False)
        self.assertTrue(gate.update(observations((1, 0, .75)))[0])
        for _ in range(4):
            self.assertEqual(gate.update(observations()).size, 0)
        self.assertTrue(gate.update(observations((1, 0, .15)))[0])
        for _ in range(5):
            gate.update(observations())
        self.assertFalse(gate.update(observations((1, 0, .15)))[0])

    def test_missing_evidence_counts_as_zero_before_admission(self):
        gate = Trust(crowded_only=False)
        row = observations((1, 0, .60))
        self.assertFalse(gate.update(row)[0])
        gate.update(observations())
        gate.update(observations())
        self.assertFalse(gate.update(row)[0])
        self.assertTrue(gate.update(row)[0])

    def test_invalid_input_cannot_consume_a_frame(self):
        gate = Trust(crowded_only=False)
        row = observations((1, 0, .60))
        self.assertFalse(gate.update(row)[0])
        with self.assertRaises(ValueError):
            gate.update(np.vstack([row, row]))
        with self.assertRaises(ValueError):
            gate.update(observations((2, 0, 1.1)))
        self.assertTrue(gate.update(row)[0])
