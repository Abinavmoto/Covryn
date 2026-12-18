"""Invariants of the motion-only experiment, independent of MOT annotations."""
import unittest

import numpy as np

from .adaptive import Adaptive, _forecast


def row(key, x, measured, *, y=20, score=1):
    return [1, key, x, y, x + 20, y + 50, 1, score, measured, y, measured + 20, y + 50, 3]


def frame(*rows):
    return np.asarray(rows, dtype=float).reshape(-1, 13)


class AdaptiveTests(unittest.TestCase):
    def test_weighting_is_per_axis_and_ties_are_finite(self):
        predictions = np.array([[[0., 0.], [4., 4.], [2., 2.]]])
        equal = np.zeros_like(predictions)
        np.testing.assert_allclose(_forecast(predictions, equal), [[2., 2.]])
        errors = np.array([[[0.01, 0.9], [0.9, 0.01], [0.9, 0.9]]])
        result = _forecast(predictions, errors)
        self.assertLess(result[0, 0], 1.)
        self.assertGreater(result[0, 1], 3.)

    def test_velocity_learns_then_empty_frame_forgets(self):
        tracker = Adaptive(640, 480, 30, scored=True)
        for t in range(8):
            values = frame(row(17, 10 + t, 11 + t))
            out = tracker.update(values)
            if t < 2:
                np.testing.assert_array_equal(out, values[:, 2:6])
        self.assertLess(tracker.errors[0, 1, 0], tracker.errors[0, 0, 0])
        self.assertGreater(out[0, 0], values[0, 2])
        self.assertEqual(tracker.update(frame()).shape, (0, 4))
        np.testing.assert_array_equal(tracker.update(values), values[:, 2:6])

    def test_identity_and_competitor(self):
        tracker = Adaptive(640, 480, 30, scored=True)
        for t in range(5):
            a = row(77, 35 + t, 36 + t)
            b = row(999, 140 - t, 140 - t)
            values = frame(a, b) if t % 2 else frame(b, a)
            orig = values.copy()
            values.flags.writeable = False
            out = tracker.update(values)
            np.testing.assert_array_equal(orig, values)
            np.testing.assert_allclose(out[:, 2:] - out[:, :2], orig[:, 4:6] - orig[:, 2:4])
            np.testing.assert_array_equal(out[values[:, 1] == 999], orig[values[:, 1] == 999, 2:6])
        clash = frame(row(77, 40, 41), row(333, 60, 69))
        np.testing.assert_array_equal(tracker.update(clash), clash[:, 2:6])

    def test_no_future_and_shared_translation(self):
        one = Adaptive(640, 480, 30, scored=False)
        two = Adaptive(640, 480, 30, scored=False)
        for t in range(3):
            values = frame(*(row(i, x + t, x + t + 1) for i, x in enumerate((30, 80, 130))))
            np.testing.assert_array_equal(one.update(values), two.update(values))
        earlier = one.predictions.copy()
        np.testing.assert_allclose(earlier[:, 2, 0], one.centre[:, 0] + 1.)
        two.update(frame(row(0, 400, 100)))
        np.testing.assert_array_equal(one.predictions, earlier)

    def test_weak_score_retains_box_centre_and_bounds_growth(self):
        tracker = Adaptive(640, 480, 25, scored=True)
        for _ in range(2):
            tracker.update(frame(row(77, 20, 20)))
        result = tracker.update(frame(row(77, 20, 40, score=0.3)))
        np.testing.assert_allclose(result, [[17.5, 20., 42.5, 70.]])

    def test_unscored_requires_directional_agreement(self):
        tracker = Adaptive(640, 480, 25, scored=False)
        for _ in range(2):
            tracker.update(frame(row(12, 20, 20)))
        # Last centre is 30, measurement is 34 and filter is 32.
        opposed = frame(row(12, 22, 24, score=0.))
        np.testing.assert_array_equal(tracker.update(opposed), opposed[:, 2:6])
        # Even with all three forecasts on one side, motion is capped.
        result = tracker.update(frame(row(12, 10, 26, score=0.)))
        np.testing.assert_allclose(result, [[11., 20., 31., 70.]])
