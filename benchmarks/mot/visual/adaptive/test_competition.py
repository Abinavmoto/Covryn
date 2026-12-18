import unittest

import numpy as np

from .competition import Competition


class TestCompetition(unittest.TestCase):
    def setUp(self):
        self.policy = Competition(640, 480, 30)
        self.boxes = np.array([[20., 10., 36., 50.], [32., 10., 48., 50.]])
        self.zoom = np.array([[.8, 16., 10., 32., 50.], [.8, 20., 10., 36., 50.]])

    def correct(self, boxes, crops):
        n = len(boxes)
        return self.policy.update(np.zeros((n, 13)), np.zeros(n), crops, np.zeros((n, 4)), boxes)

    def test_bounded_shift_and_peer_veto(self):
        original = self.boxes.copy()
        corrected = self.correct(self.boxes, self.zoom)
        np.testing.assert_array_equal(corrected[0], [19., 10., 35., 50.])
        np.testing.assert_array_equal(corrected[1], self.boxes[1])
        np.testing.assert_array_equal(self.boxes, original)
        reverse = self.correct(self.boxes[::-1], self.zoom[::-1])
        np.testing.assert_array_equal(reverse[::-1], corrected)

    def test_ambiguous_or_missing_crop(self):
        self.zoom[0, 1:] = [26., 10., 42., 50.]
        self.zoom[1, :] = np.nan
        np.testing.assert_array_equal(self.correct(self.boxes, self.zoom), self.boxes)

    def test_no_competition_and_heavy_overlap(self):
        for n in (0, 1):
            np.testing.assert_array_equal(self.correct(self.boxes[:n], self.zoom[:n]), self.boxes[:n])
        for offset in (1., 40.):
            boxes = self.boxes.copy()
            boxes[1] = boxes[0] + [offset, 0, offset, 0]
            np.testing.assert_array_equal(self.correct(boxes, self.zoom), boxes)

    def test_alignment(self):
        with self.assertRaises(ValueError):
            self.correct(self.boxes, self.zoom[:1])
