import unittest

import numpy as np

from .geometry import Geometry


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.geometry = Geometry(640, 480, 30)

    def apply(self, boxes):
        rows = np.zeros((len(boxes), 13))
        rows[:, 2:6] = rows[:, 8:12] = np.asarray(boxes).reshape(-1, 4)
        source = rows.copy()
        n = len(boxes)
        result = self.geometry.update(rows, np.zeros(n), np.full((n, 5), np.nan),
                                      np.full((n, 4), np.nan))
        np.testing.assert_array_equal(rows, source)
        return result

    def test_empty_and_fixed_shape(self):
        self.assertEqual(self.apply([]).shape, (0, 4))
        boxes = [[0., 10., 44., 110.], [110., 10., 132., 60.]]
        np.testing.assert_array_equal(self.apply(boxes), boxes)

    def test_small_and_large_caps_keep_centers(self):
        boxes = [[20., 10., 50., 110.], [20., 25., 80., 225.], [200., 20., 255., 120.]]
        np.testing.assert_allclose(self.apply(boxes), [
            [18.5, 10., 51.5, 110.], [18.5, 25., 81.5, 225.], boxes[2],
        ])

    def test_aspect_limit_and_no_carry(self):
        narrow = [70., 10., 119., 110.]
        neighbor = [0., 10., 25., 110.]
        mixed = self.apply([narrow, neighbor])
        np.testing.assert_array_equal(mixed[0], [69.5, 10., 119.5, 110.])
        np.testing.assert_array_equal(self.apply([neighbor, narrow]), mixed[::-1])
        np.testing.assert_array_equal(self.apply([narrow]), [narrow])
