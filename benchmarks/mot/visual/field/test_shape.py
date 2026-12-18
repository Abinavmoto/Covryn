"""Temporal isolation and threshold behavior for prior-height restoration."""

import unittest

import numpy as np

from .shape import Shape


def row(t, key=1, x=20, confidence=.8, height=130, measured=120):
    return [t, key, x, 10., x + 40., 10. + height, 1, confidence, x, 10., x + 40., 10. + measured, t]


class ShapeTests(unittest.TestCase):
    def step(self, method, *observations):
        rows = np.asarray(observations, dtype=float).reshape(-1, 13)
        det = rows[:, [0, 8, 9, 10, 11, 7]]
        rows.flags.writeable = det.flags.writeable = False
        return method.update(rows, det)

    def setup_past(self, method):
        for t in range(1, 6):
            self.step(method, row(t))

    def test_reference_count_does_not_include_current_frame(self):
        live = Shape()
        for t in range(1, 5):
            self.step(live, row(t))
        weak = row(5, confidence=.3, height=100., measured=95)
        self.assertEqual(self.step(live, weak).tolist(), [weak[2:6]])
        self.step(live, row(6))
        self.assertEqual(self.step(live, row(7, confidence=.3, height=100., measured=95)).tolist(),
                         [[18., 5., 62., 115.]])

    def test_gap_and_expiry(self):
        live = Shape()
        self.setup_past(live)
        self.step(live)
        weak = row(7, confidence=.3, height=100., measured=95)
        self.assertEqual(self.step(live, weak).tolist(), [weak[2:6]])
        live = Shape()
        self.setup_past(live)
        for t in range(6, 32):
            self.step(live, row(t, confidence=.4))
        self.assertEqual(self.step(live, row(32, confidence=.3, height=100., measured=95)).tolist(),
                         [weak[2:6]])

    def test_raw_corroboration_and_bold(self):
        weak = row(6, confidence=.3, height=100., measured=100)
        for bold in (False, True):
            live = Shape(bold=bold)
            self.setup_past(live)
            result = self.step(live, weak)
            np.testing.assert_allclose(result, [[17., 2.5, 63., 117.5]] if bold else [weak[2:6]])

    def test_veto_neighbors_and_identity(self):
        live = Shape()
        self.setup_past(live)
        weak = row(6, confidence=.3, height=100., measured=95)
        peer = row(6, key=2, x=40)
        np.testing.assert_array_equal(self.step(live, weak, peer), [weak[2:6], peer[2:6]])
        other = row(7, key=2, x=100, confidence=.3, height=100., measured=95)
        np.testing.assert_array_equal(self.step(live, other), [other[2:6]])
