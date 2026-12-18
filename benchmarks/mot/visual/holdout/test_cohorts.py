"""Gap attribution tests use synthetic one-camera traces."""

import unittest

import numpy as np

from ...trials.paired import Trace
from .cohorts import audit


def run(ids, people=None):
    n = len(ids)
    keys = np.column_stack((np.arange(n) + 1, people or [1] * n))
    return Trace(keys, np.array(ids), np.zeros(n, bool), np.zeros(n, bool), np.array([]), {})


class CohortTests(unittest.TestCase):
    def test_shared_center_credited_once(self):
        old = run([0] * 7)
        first = run([0, -1, 0, -1, 0, 0, 0])
        second = run([0, 0, 0, -1, 0, -1, 0])
        r = audit(old, first, second, old)
        self.assertEqual((r["overlap"], r["cohort"], r["restored_triplets"]), (1, 3, 3))
        self.assertEqual((r["majority_cohort"], r["majority_restored"]), (2, 2))
        self.assertEqual((r["disputed_cohort"], r["disputed_restored"]), (1, 1))

    def test_widened_gap_and_broken_flank_cannot_pass(self):
        old = run([8] * 7)
        first = run([8, -1, 8, 8, 8, 8, 8])
        second = run([8, 8, 8, 8, 8, -1, 8])
        r = audit(old, first, second, run([8, 8, 9, 8, -1, -1, 8]))
        self.assertEqual(r["majority_broken_flanks"], 1)
        self.assertEqual(r["disputed_missing_center"], 1)
        self.assertEqual(r["masked_missing_neighbor"], 1)
        self.assertEqual((r["isolated"], r["restored_triplets"]), (0, 0))

    def test_wrong_id_and_new_isolated_losses(self):
        old = run([7] * 9)
        disputed = run([7, -1, 7, 7, -1, -1, 7, 7, 7])
        r = audit(old, old, disputed, run([7, 8, 7, 7, 7, -1, 7, -1, 7]))
        self.assertEqual((r["disputed_wrong_center_id"], r["changed_id"]), (1, 1))
        self.assertEqual((r["new_isolated"], r["new_isolated_from_matched"]), (2, 1))
        self.assertEqual((r["lost"], r["restored_triplets"]), (2, 0))

    def test_reappearing_known_gap_is_not_new(self):
        old = run([2, 2, 2])
        gap = run([2, -1, 2])
        r = audit(old, gap, old, gap)
        self.assertEqual((r["majority_missing_center"], r["isolated"], r["new_isolated"]), (1, 1, 0))

    def test_disputed_gains_can_be_lost_outside_merged_cohort(self):
        old = run([2, -1, 2])
        disputed = run([2, 2, 2])
        r = audit(old, old, disputed, old)
        self.assertEqual((r["isolated"], r["new_isolated"], r["isolated_vs_disputed"]), (0, 0, 1))

    def test_require_same_person_frame_keys_in_all_traces(self):
        old = run([4, 4, 4])
        for i in range(1, 4):
            traces = [old] * 4
            traces[i] = run([4, 4, 4], people=[1, 2, 1])
            with self.assertRaises(ValueError):
                audit(*traces)
