"""Synthetic checks for the post-hoc truck area control."""

from unittest import TestCase

import numpy as np

from .area_filter import AreaAdmission


EMPTY = np.empty((0, 5))


class AreaAdmissionTests(TestCase):
    def test_bounds_inclusive_per_id_and_in_source_order(self):
        rows = np.array([[0, 0, 74, 10, 1], [0, 0, 50, 50, 3],
                         [0, 0, 51, 50, 4], [0, 0, 75, 10, 2]], dtype=float)
        rows.setflags(write=False)
        gate = AreaAdmission(100, 100)
        np.testing.assert_array_equal(gate.update(rows), rows[[1, 3]])
        small = rows.copy()
        small[:, 2] = 1
        np.testing.assert_array_equal(gate.update(small), small[[1, 3]])
        np.testing.assert_array_equal(AreaAdmission(100, 100).update(small), EMPTY)

    def test_late_admission_does_not_rewrite_past_or_fill_gaps(self):
        gate = AreaAdmission(100, 100)
        small = np.array([[0., 0., 20., 20., 1.]])
        good = np.array([[0., 0., 30., 30., 1.]])
        early = gate.update(small)
        np.testing.assert_array_equal(gate.update(good), good)
        for _ in range(4):
            np.testing.assert_array_equal(gate.update(EMPTY), EMPTY)
        np.testing.assert_array_equal(gate.update(small), small)
        for _ in range(5):
            gate.update(EMPTY)
        np.testing.assert_array_equal(gate.update(small), EMPTY)
        np.testing.assert_array_equal(early, EMPTY)

    def test_invalid_frame_is_not_consumed(self):
        with self.assertRaises(ValueError):
            AreaAdmission(0, 100)
        gate = AreaAdmission(100, 100)
        good = np.array([[0., 0., 30., 30., 1.]])
        gate.update(good)
        for _ in range(4):
            gate.update(EMPTY)
        for invalid in (good[:, :4], np.vstack([good, good]), good * np.nan,
                        np.array([[0., 0., 0., 1., 1.]])):
            with self.assertRaises(ValueError):
                gate.update(invalid)
        small = np.array([[0., 0., 5., 5., 1.]])
        np.testing.assert_array_equal(gate.update(small), small)
