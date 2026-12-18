import unittest

import numpy as np

from .diagnose import bins, identity, source_breakdown


class DiagnosisTests(unittest.TestCase):
    def test_overlaps_and_competing_matches(self):
        overlap = np.array([[0., .1, .3, .49, .5, .7], [0., 0., .2, .31, .1, .2]])
        status = np.array([0, 0, 0, 0, 0, 1])
        result = bins(overlap, status, np.array([False, True]))
        self.assertEqual(dict(result), dict(no_overlap=1, low=1, near_missed=1,
                                          near_matched_only=1, eligible=1))
        with self.assertRaises(ValueError):
            bins(overlap, status - 1, np.array([False, True]))

    def test_gap_requires_a_match_on_both_observed_endpoints(self):
        base = {(t, i): 1 for t in (1, 3) for i in range(4)}
        actual = {k: 1 for k in base if k not in ((1, 2), (3, 3))}
        actual[2, 2] = 1  # A forecast on the gap frame does not count.
        before = {(t, i): i for t, i in base}
        after = {(t, i): i for t, i in actual}
        after[3, 1] = 5
        result = identity(base, actual, before, after, 2)
        for k in ("same", "different", "unknown", "withheld_same"):
            self.assertEqual(result[k], 1)
        self.assertEqual(result.total(), 4)
        self.assertEqual(identity(base, actual, before, after, 1).total(), 0)

    def test_no_ground_truth_and_empty_frame(self):
        empty = np.zeros(0, bool)
        self.assertEqual(bins(np.empty((0, 1)), np.array([0]), empty)["no_overlap"], 1)
        self.assertEqual(bins(np.empty((0, 0)), empty, empty).total(), 0)

    def test_consecutive_means_observed_even_if_previously_hidden(self):
        base = {(1, 7): 1, (2, 7): 0, (4, 7): 0, (8, 7): 1, (8, 8): 0}
        actual = {(2, 7): 0, (3, 7): 0, (4, 7): 0, (8, 7): 0, (8, 8): -1}
        result = source_breakdown(base, actual, 3)
        self.assertEqual(dict(result), dict(first=1, returning=1, consecutive=1, forecast=1))
