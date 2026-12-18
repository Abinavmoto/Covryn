import unittest

import numpy as np

from .perspective import Perspective


def rows(filtered, raw=None):
    data = np.zeros((len(filtered), 13))
    data[:, 1] = np.arange(len(filtered)) + 1
    data[:, 2:6] = filtered
    data[:, 6] = 1
    data[:, 8:12] = filtered if raw is None else raw
    return data


class PerspectiveTests(unittest.TestCase):
    def test_visible_projection_and_measured_contact(self):
        predictor = Perspective(100, 80, 25, scored=False)
        self.assertAlmostEqual(predictor.gain, 0.5252578, places=6)
        data = rows([(-2, 4, 20, 50), (-2, 4, 20, 50), (8, 6, 38, 81)],
                    [(1, 5, 21, 49), (0, 5, 21, 49), (9, 7, 38, 79)])
        saved = data.copy()
        result = predictor.update(data)
        gain = predictor.gain
        np.testing.assert_allclose(result, [(0, 4, 20 + 2*gain, 50),
                                            (0, 4, 20, 50), (8, 6 - gain, 38, 80)])
        np.testing.assert_array_equal(data, saved)

    def test_two_sided_clip_and_degenerate_projection(self):
        predictor = Perspective(100, 80, 25, scored=False)
        data = rows([(-3, 4, 104, 50), (-20, 6, -4, 30)],
                    [(1, 5, 98, 50), (1, 6, 5, 30)])
        np.testing.assert_array_equal(predictor.update(data), [(0, 4, 100, 50), (1, 6, 5, 30)])

    def test_full_extent_needs_three_peers_and_one_clipped_side(self):
        predictor = Perspective(100, 80, 25, scored=True)
        data = rows([(0, 4, 6, 44), (0, 0, 5, 30), (12, 3, 22, 43),
                     (31, 6, 41, 46), (51, 6, 81, 36)])
        exact = data[:, 2:6].copy()
        exact[0, 0] = -4
        np.testing.assert_array_equal(predictor.update(data), exact)
        np.testing.assert_array_equal(predictor.update(data[:-1]), data[:-1, 2:6])
        np.testing.assert_array_equal(predictor.update(data[::-1]), exact[::-1])

    def test_empty_update_and_invalid_camera(self):
        for scored in (False, True):
            p = Perspective(100, 80, 25, scored=scored)
            self.assertEqual(p.update(np.empty((0, 13))).shape, (0, 4))
            with self.assertRaises(ValueError):
                Perspective(100, 80, 0, scored=scored)
