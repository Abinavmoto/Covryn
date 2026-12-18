"""Causality, portability, calibration and data separation checks."""

import unittest

import numpy as np

from .risk import Features, NAMES, Risk, matrix, predict
from .train_risk import diagnostics, fit_models


def sample():
    return np.asarray([
        [1, 4, 5, 4, 15, 24, 1, .9, 6, 5, 16, 25, 2],
        [1, 9, 9, 5, 19, 25, 1, .2, 9, 5, 19, 25, 3],
        [2, 9, 7, 3, 17, 23, 1, .7, 7, 2, 17, 22, 4],
        [4, 4, 7, 3, 17, 23, 1, .95, 9, 2, 19, 22, 5],
    ], dtype=float)


class RiskTests(unittest.TestCase):
    def test_future_observations_cannot_change_prefix(self):
        a = sample()
        untouched = a.copy()
        model = dict(features=NAMES, coefficients=list(np.linspace(-1, 1, len(NAMES))),
                     intercept=-.2)
        streaming = Risk(100, 100, 25, scored=True, model=model)
        out = np.concatenate([streaming.update(a[a[:, 0] == i]) for i in range(1, 5)])
        full = matrix(a, 100, 100, 25, scored=True)
        np.testing.assert_allclose(out, predict(full, model))
        np.testing.assert_array_equal(full[:3], matrix(a[:3], 100, 100, 25, scored=True))
        np.testing.assert_array_equal(a, untouched)
        self.assertEqual(full[-1, NAMES.index("gap")], np.log2(3) / 5)

    def test_scaled_reordered_and_reidentified_rows(self):
        a = sample()
        b = a[[1, 0, 2, 3]]
        b[:, 1] += 100
        b[:, 2:6] *= 2
        b[:, 8:12] *= 2
        b[:, 12] += 500
        other = matrix(b, 200, 200, 25, scored=True)
        np.testing.assert_allclose(matrix(a, 100, 100, 25, scored=True), other[[1, 0, 2, 3]])

    def test_unscored_ignores_confidence_and_missing_boxes(self):
        a = sample()
        b = a.copy()
        b[:, 7] = 1 - a[:, 7]
        a[1, 6] = 0
        np.testing.assert_array_equal(matrix(a, 100, 100, 25, scored=False),
                                      matrix(b[[0, 2, 3]], 100, 100, 25, scored=False))

    def test_expiration_and_invalid_data(self):
        state = Features(100, 100, 10, scored=True)
        a = sample()[:1]
        with self.assertRaises(ValueError):
            state.update(1, [4, 4], a[:, 2:6], a[:, 8:12], a[:, 7])
        with self.assertRaises(ValueError):
            state.update(1, [4], a[:, 2:6], np.zeros((1, 4)), a[:, 7])
        state.update(1, [4], a[:, 2:6], a[:, 8:12], a[:, 7])
        with self.assertRaises(ValueError):
            state.update(1, [], [], [], [])
        state.update(27, [], [], [], [])
        self.assertFalse(state.last)

    def test_outer_and_inner_no_label_leakage(self):
        data = {}
        for name in "ABCD":
            x = np.zeros((30, len(NAMES)))
            x[:, 0] = np.arange(30) % 2
            status = (1 - x[:, 0]).astype(int)
            status[:2] = 1 - status[:2]
            status[2] = -1
            data[name] = (x, status)
        before = fit_models(data)
        data["A"][1][:] = 1
        data["B"][0][2, :] += 99  # ignored sample
        after = fit_models(data)
        self.assertNotIn("A", before["A"]["training"])
        self.assertEqual(before["A"], after["A"])
        self.assertNotEqual(before["full"], after["full"])

    def test_ignored_rows_excluded_from_calibration(self):
        result = diagnostics(np.array([0, 1, -1]), np.array([.9, .1, .99]))
        self.assertAlmostEqual(result["brier"], .01)
        self.assertEqual(result["withheld"]["0.9"], dict(fp=1, tp=0, ignored=1))
        self.assertEqual(sum(b["n"] for b in result["reliability"]), 2)
