import unittest

import numpy as np

from .geometry import Geometry


def observation(k=1, scale=1., dx=0.):
    row = np.zeros(13)
    row[1] = k
    row[2:6] = np.array([100., 50., 150., 150.]) * scale
    row[8:12] = row[2:6] + [dx, 0., dx, 0.]
    return row


class GeometryTests(unittest.TestCase):
    def setUp(self):
        self.model = Geometry(640, 480, 30)

    def step(self, rows, crops=None):
        n = len(rows)
        source = np.asarray(rows).reshape(n, 13)
        before = source.copy()
        zoom = np.full((n, 5), np.nan) if crops is None else np.asarray(crops)
        result = self.model.update(source, np.zeros(n), zoom, np.full((n, 4), np.nan))
        np.testing.assert_array_equal(source, before)
        return result

    def test_agreement_and_missing_crop(self):
        box = observation()
        np.testing.assert_array_equal(self.step([box])[0], box[2:6])
        np.testing.assert_array_equal(self.step([box], [[0., 0., 0., 500., 500.]])[0], box[2:6])

    def test_relative_displacement_survives_scale_change_and_reordering(self):
        self.step([observation(dx=8.), observation(k=2)])
        out = self.step([observation(k=2), observation(scale=2.)])
        np.testing.assert_allclose(out[0], [100., 50., 150., 150.])
        # The prior 2-pixel correction becomes 4 at twice the scale, weighted by 1/2.
        np.testing.assert_allclose(out[1], [202., 100., 302., 300.])

    def test_gap_discards_old_offsets(self):
        self.step([observation(dx=10.)])
        self.assertEqual(self.step([]).shape, (0, 4))
        np.testing.assert_allclose(self.step([observation()])[0], observation()[2:6])
        self.step([observation(dx=10.)])
        self.step([observation(k=2)])
        np.testing.assert_allclose(self.step([observation()])[0], observation()[2:6])

    def test_oversized_crop_is_bounded_and_decays(self):
        out = self.step([observation()], [[.9, 0., 0., 640., 480.]])[0]
        np.testing.assert_allclose(out[2:] - out[:2], [70., 120.])
        np.testing.assert_allclose((out[:2] + out[2:]) / 2, [137.5, 110.])
        for _ in range(3):
            latest = self.step([observation()])[0]
        np.testing.assert_allclose(latest, observation()[2:6])
