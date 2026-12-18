"""Cohort scoring fixtures use raw track IDs and explicit frame numbers."""

import unittest

import numpy as np

from ...trials.paired import Trace
from .cohort import audit, diagnose


def run(ids, *, times=None, people=None):
    n = len(ids)
    keys = np.column_stack((times or range(1, n + 1), people or [1] * n))
    return Trace(keys, np.array(ids), np.zeros(n, bool), np.zeros(n, bool), np.array([]), {})


class CohortTests(unittest.TestCase):
    def test_only_full_triplet_with_original_identity_counts(self):
        merged = run([0, 0, 0])
        majority = run([0, -1, 0])
        for ids, category in (([0, 0, 0], "restored_triplets"),
                              ([0, -1, -1], "missing_center"),
                              ([0, 1, 0], "wrong_center_id"),
                              ([3, 0, 0], "broken_flanks")):
            with self.subTest(ids=ids):
                result = audit(merged, majority, run(ids))
                self.assertEqual(result["cohort"], 1)
                self.assertEqual(result[category], 1)
                self.assertEqual(result["masked_missing_neighbor"], int(ids == [0, -1, -1]))
                self.assertEqual(result["restored_triplets"], int(category == "restored_triplets"))

    def test_new_losses_and_shortened_gaps(self):
        merged = run([2] * 8)
        majority = run([2, -1, 2, -1, -1, 2, 2, 2])
        result = audit(merged, majority, run([2, 2, 2, -1, 2, 2, -1, 2]))
        self.assertEqual(result["restored_triplets"], 1)
        self.assertEqual(result["isolated"], 2)
        self.assertEqual(result["new_isolated"], 2)
        self.assertEqual(result["new_isolated_from_matched"], 1)

    def test_neighbours_must_be_same_person_and_adjacent_frames(self):
        for keys in (dict(times=[1, 2, 4]), dict(people=[4, 4, 5])):
            merged = run([3, 3, 3], **keys)
            majority = run([3, -1, 3], **keys)
            self.assertEqual(audit(merged, majority, merged)["cohort"], 0)
            with self.assertRaises(ValueError):
                audit(merged, run([3, -1, 3]), merged)

    def test_exclude_preexisting_miss_and_flanking_switch(self):
        merged = run([1, -1, 1, 1, 1])
        majority = run([1, -1, 1, -1, 2])
        self.assertEqual(audit(merged, majority, merged)["cohort"], 0)

    def test_diagnosis_joins_raw_tracker_and_treats_nan_as_abstention(self):
        merged = run([6] * 3)
        majority = run([6, -1, 6])
        rows = np.zeros((2, 13))
        rows[:, :2] = [[2, 1], [2, 6]]
        other = np.zeros((2, 4))
        zoom = np.zeros((2, 5))
        zoom[1, 0] = np.nan
        result = diagnose(merged, majority, rows, np.zeros(2), zoom, other)
        self.assertEqual(result["two_veto_one_abstention"], 1)
        self.assertEqual(result["zoom_only"], 0)
        self.assertEqual(result["unanimous"], 0)
        self.assertEqual(diagnose(merged, merged, rows, np.zeros(2), zoom, other)["cohort"], 0)
