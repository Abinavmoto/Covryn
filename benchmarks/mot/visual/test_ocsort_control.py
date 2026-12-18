"""Exercise OC-SORT's constructor and emission rules without MOT labels."""

import unittest

import numpy as np

from benchmarks.mot.setup_baselines import sources
from .ocsort_control import factory, METHODS


class ConfirmationTests(unittest.TestCase):
    def setUp(self):
        try:
            sources("ocsort")
        except FileNotFoundError as error:
            self.skipTest(str(error))
        self.hit = np.array([[10., 20., 40., 75., 0.9]])
        self.hit.flags.writeable = False
        self.empty = np.empty((0, 5))

    def frames(self, stream):
        outputs = {}
        for method in METHODS:
            step = factory(method, 30, 640, 480)
            outputs[method] = [i for i, rows in enumerate(stream, 1) if len(step(rows))]
        return outputs

    def test_startup_grace_shortens_as_well(self):
        stream = [self.empty] + [self.hit] * 4
        self.assertEqual(self.frames(stream), {"ocsort": [2, 3, 5], "ocsort_one": [3, 4, 5]})

    def test_birth_hit_count_starts_at_zero_and_gap_resets_it(self):
        stream = [self.empty] * 3 + [self.hit] * 4 + [self.empty] + [self.hit] * 3
        self.assertEqual(self.frames(stream), {"ocsort": [7, 11], "ocsort_one": [5, 6, 7, 9, 10, 11]})

    def test_no_low_score_pass_or_boundary_admission(self):
        boundary = np.array([[10., 20., 40., 75., 0.5]])
        self.assertEqual(self.frames([boundary] * 6), {"ocsort": [], "ocsort_one": []})
