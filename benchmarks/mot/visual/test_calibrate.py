"""Calibration tests use no video frames or labels from MOTChallenge."""

import unittest

import numpy as np

from .calibrate import TEST, TRAIN, features, fit, metrics, predict, shortlist


class CalibrationTests(unittest.TestCase):
    def test_disjoint_scenes_and_frame_quota(self):
        self.assertEqual([name[6:8] for name in TRAIN], ["02", "04", "10", "13"])
        self.assertEqual([name[6:8] for name in TEST], ["05", "09", "11"])
        rows = np.zeros((10, 13))
        rows[:, 0] = [1] * 4 + [3] * 3 + [4] * 3
        p = np.array([.99] * 4 + [.1, .6, .6, .8, .7, .4])
        np.testing.assert_array_equal(np.flatnonzero(shortlist(rows, p, 4)), [5, 7])

    def test_grouped_ap_is_invariant_to_tie_order(self):
        p = np.array([.8, .8, .5, .1])
        for y in (np.array([1, 0, 1, 0]), np.array([0, 1, 1, 0])):
            report = metrics(y, p)
            self.assertAlmostEqual(report["ap"], (.5 + 2 / 3) / 2)
            self.assertAlmostEqual(report["brier"], (.04 + .64 + .25 + .01) / 4)
            self.assertAlmostEqual(report["log_loss"], -np.log(.8 * .2 * .5 * .9) / 4)
        self.assertIsNone(metrics(np.zeros(4), p)["ap"])
        self.assertEqual(metrics(y, np.ones(4))["ap"], .5)

    def test_abstaining_proposal_differs_from_zero_confidence(self):
        boxes = np.array([[0, 0, 10, 10]] * 3)
        zoom = np.full((3, 5), np.nan)
        zoom[0] = [.7, 0, 0, 10, 5]
        zoom[1, 0] = 0.
        other = np.full((3, 4), np.nan)
        x = features(np.array([0., .5, 1.]), boxes, zoom, other)
        self.assertTrue(np.isfinite(x[:, 0]).all())
        self.assertEqual(x[0, 2], .5)
        self.assertEqual(x[1, 1], 0.)
        self.assertTrue(np.isnan(x[1, 2]) and np.isnan(x[2, 1]))
        zoom[2, 1] = 0.
        with self.assertRaises(ValueError):
            features(np.ones(3), boxes, zoom, other)

    def test_imputation_and_scaling_never_use_test_rows(self):
        x = np.array([[-1., .2, np.nan], [0., np.nan, np.nan], [1., .4, np.nan]])
        y = np.array([0., 1., 1.])
        model = fit(x, y)
        np.testing.assert_allclose(model["fill"], [0., .3, 0.])
        self.assertEqual(len(model["slopes"]), 5)
        test = np.array([[3., np.nan, .4], [-1e4, .9, .2]])
        self.assertAlmostEqual(predict(model, test[:1])[0], predict(model, test)[0])
        self.assertTrue(np.isfinite(predict(model, test)).all())
        small = fit(x[:, :1], y)
        self.assertEqual(len(small["slopes"]), 1)
        self.assertAlmostEqual(float(predict(small, x[:, :1]).mean()), float(y.mean()), places=6)
