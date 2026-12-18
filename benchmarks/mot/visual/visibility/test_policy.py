"""Synthetic observations only. The adaptive reference uses fixed test coefficients."""

import unittest
from unittest.mock import Mock

import numpy as np

from ..adaptive.identity import DIM
from ..adaptive.learned import AXIS, SHAPE
from ..adaptive.policy import Comparison
from ..repairs.policy import Reports
from ..returning.calibrate import FEATURES
from .policy import METHODS, PRIMARY, Continuity, complete


def reference(fps=10):
    calibration = dict(features=FEATURES, intercept=-5., coefficients=[0.] * len(FEATURES))
    correction = dict(axis=np.zeros((2, len(AXIS))), shape=np.zeros((len(SHAPE), 2)))
    return Comparison(640, 480, fps, calibration, correction)


def frame(t, ids=(7,), strong=True):
    n = len(ids)
    rows = np.zeros((n, 13))
    rows[:, 0], rows[:, 1], rows[:, 6], rows[:, 12] = t, ids, 1, t
    rows[:, 7] = .9 if strong else .1
    rows[:, 2:6] = [50., 50., 80., 140.]
    rows[:, [2, 4]] += 100 * np.arange(n)[:, None]
    rows[:, 8:12] = rows[:, 2:6]
    support = .9 if strong else 0.
    zoom = np.column_stack((np.full(n, support), rows[:, 2:6]))
    return rows, np.full(n, .01 if strong else .95), zoom, np.full((n, 4), support), np.ones((n, DIM))


class ContinuityTests(unittest.TestCase):
    def test_only_reference_admissions_start_or_refresh_the_window(self):
        for fps, allowance in ((1, 0), (10, 4), (25, 10)):
            with self.subTest(fps=fps):
                live = Continuity(reference(fps), fps)
                # The first strong observation alone is insufficient. Two
                # corroborated hits admit the ID under the adaptive policy.
                self.assertFalse(live.update(*frame(1))[PRIMARY].keep[0])
                self.assertTrue(live.update(*frame(2))["adaptive"].keep[0])
                for i in range(1, allowance + 3):
                    result = live.update(*frame(i + 2, strong=False))
                    self.assertFalse(result["adaptive"].keep[0])
                    self.assertEqual(result[PRIMARY].keep[0], i <= allowance)

        live = Continuity(reference(), 10)
        decisions = [live.update(*frame(t, strong=t in (1, 2, 4, 5))) for t in range(1, 11)]
        self.assertEqual([i for i, r in enumerate(decisions, 1) if r["adaptive"].keep[0]], [2, 5])
        self.assertEqual([i for i, r in enumerate(decisions, 1) if r[PRIMARY].keep[0]], list(range(2, 10)))

    def test_missing_id_loses_allowance_even_if_another_id_remains(self):
        live = Continuity(reference(), 10)
        for t in (1, 2):
            live.update(*frame(t, (7, 8)))
        for t, ids, expected in (
            (3, (8, 9), [True, False]),
            (4, (7, 9, 8), [False, False, True]),
            (5, (), []),
            (6, (8,), [False]),
        ):
            reports = live.update(*frame(t, ids, strong=False))
            self.assertEqual(reports[PRIMARY].keep.tolist(), expected)
            for report in reports.values():
                self.assertEqual(report.keep.shape, (len(ids),))
                self.assertEqual(report.boxes.shape, (len(ids), 4))
                self.assertEqual(report.predictions.shape, (0, 5))

    def test_controls_and_ablations_stay_aligned_with_independent_reference(self):
        live, baseline = Continuity(reference(), 10), reference()
        prefix = []
        for t in range(1, 4):
            inputs = frame(t, (3, 6, 9, 12), strong=t < 3)
            original = tuple(a.copy() for a in inputs)
            expected = baseline.update(*original)
            reports = live.update(*inputs)
            self.assertEqual(set(reports), set(METHODS) - {"ocsort"})
            for old, new in zip(original, inputs, strict=True):
                np.testing.assert_array_equal(old, new)
            for k in ("merged", "adaptive", "geometry_only"):
                np.testing.assert_array_equal(reports[k].keep, expected[k].keep)
                np.testing.assert_array_equal(reports[k].boxes, expected[k].boxes)
            np.testing.assert_array_equal(reports["extent"].keep, expected["adaptive"].keep)
            np.testing.assert_array_equal(reports["all_observed"].keep, expected["merged"].keep)
            np.testing.assert_array_equal(reports["retention"].boxes, expected["adaptive"].boxes)
            np.testing.assert_array_equal(reports[PRIMARY].keep, reports["retention"].keep)
            for k in ("extent", "all_observed", PRIMARY):
                np.testing.assert_array_equal(reports[k].boxes, complete(expected["adaptive"].boxes))
            prefix.append((reports, {k: (r.keep.copy(), r.boxes.copy()) for k, r in reports.items()}))
        self.assertTrue(reports[PRIMARY].keep.all())
        self.assertFalse(reports["adaptive"].keep.any())
        # Later gaps, reappearances and new IDs cannot rewrite earlier reports.
        for t, ids in enumerate(((), (12, 3), (3, 25, 12)), 4):
            live.update(*frame(t, ids))
        for reports, saved in prefix:
            for k, (keep, boxes) in saved.items():
                np.testing.assert_array_equal(reports[k].keep, keep)
                np.testing.assert_array_equal(reports[k].boxes, boxes)

    def test_reject_invalid_rates_and_unobserved_predictions(self):
        for fps in (0, -1, np.inf, np.nan):
            with self.assertRaises(ValueError):
                Continuity(None, fps)
        stub = Mock()
        stub.update.return_value = {"adaptive": Reports(np.array([True]), np.zeros((1, 4)), np.ones((1, 5)))}
        live = Continuity(stub, 10)
        with self.assertRaisesRegex(ValueError, "forecasts"):
            live.update(*frame(1))
        self.assertEqual(live.remaining, {})


class CompletionTests(unittest.TestCase):
    def test_bounded_extension_taper_order_and_nonmutation(self):
        boxes = np.array([[10., 0., 20., 20.], [100., 0., 180., 100.],
                          [200., 0., 250., 100.], [300., 0., 362.5, 100.]])
        boxes.flags.writeable = False
        result = complete(boxes)
        np.testing.assert_allclose(result[:, 3], [35, 100, 100, 100])
        np.testing.assert_allclose(result[:, 2] - result[:, 0], [11.5, 80, 57.5, 67.1875])
        np.testing.assert_allclose(result[:, 0] + result[:, 2], boxes[:, 0] + boxes[:, 2])
        np.testing.assert_array_equal(result[:, 1], boxes[:, 1])
        np.testing.assert_array_equal(complete(boxes[::-1]), result[::-1])
        for n in range(4):
            unchanged = complete(boxes[:n])
            np.testing.assert_array_equal(unchanged, boxes[:n])
            self.assertFalse(np.shares_memory(unchanged, boxes))

    def test_height_requires_clearance_and_stops_at_typical_feet_or_scale(self):
        boxes = np.array([[0., 0., 10., 100.]] * 4)
        for top, bottom, expected in ((55, 75, 75), (30, 70, 100), (-20, 50, 60)):
            boxes[0, [1, 3]] = top, bottom
            self.assertEqual(complete(boxes)[0, 3], expected)
