"""The diagnostic must keep every report and only swap the intended edges."""

import unittest

from .diagnose import limits, separate


class AxisTests(unittest.TestCase):
    def test_spare_boxes_cannot_move_between_frames(self):
        result = limits([1, 1, 1, 3], [1, 2, 2, 3, 3], [1, 2, 2, 3])
        self.assertEqual(result, dict(max_matches=2, frames_below_source=1, min_lost=2))

    def test_swap_stored_coordinates_exactly(self):
        old = "3,2,10.000000,8,4.20,15.0,1,-1,-1,-1\n"
        new = "3,2,9.875001,8,4.45,20.5,1,-1,-1,-1\n"
        horizontal, vertical = separate(old, new)
        self.assertEqual(horizontal, ["3,2,9.875001,8,4.45,15.0,1,-1,-1,-1"])
        self.assertEqual(vertical, ["3,2,10.000000,8,4.20,20.5,1,-1,-1,-1"])

    def test_reject_misalignment_or_other_edits(self):
        old = "3,2,10,8,4,15,1,-1,-1,-1\n"
        for value in ("", old * 2, old.replace("3,2", "3,4"), old.replace("3,2", "4,2"),
                      old.replace(",8,", ",9,"), old.replace("-1", "0"), old[:-4]):
            with self.subTest(value=value), self.assertRaises(ValueError):
                separate(old, value)
