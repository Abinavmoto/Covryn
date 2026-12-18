"""Exercise state transitions and ensure comparisons cannot conceal a regression."""

import unittest

import numpy as np

from ..repairs.forecast import Forecast
from ..repairs.test_policy import sample
from .policy import Comparison, METHODS, PRIMARY
from .score import per_video


def live():
    return Comparison(960, 540, 30)


class AdmissionTests(unittest.TestCase):
    def test_dispute_does_not_immediately_revoke_admission(self):
        model = live()
        model.update(*sample(1, score=.8, support=1.))
        for t in (2, 3, 4):
            result = model.update(*sample(t, score=.8, support=0., risk=.95))
            self.assertEqual(set(result), set(METHODS))
            self.assertEqual(result["disputed"].keep[0], t == 2)
            self.assertEqual(result[PRIMARY].keep[0], t < 4)
            self.assertTrue(result["continuous"].keep[0])
            self.assertEqual(len(result[PRIMARY].predictions), 0)
        self.assertTrue(model.update(*sample(5))[PRIMARY].keep[0])

    def test_empty_frame_resets_admission_and_weak_dispute_retires(self):
        model = live()
        model.update(*sample(1, score=.1, support=1.))
        for t in (2, 3):
            result = model.update(*sample(t, score=.1, support=0., risk=.95))
        self.assertFalse(result[PRIMARY].keep[0])
        self.assertTrue(result["continuous"].keep[0])
        self.assertNotIn(7, model.admitted)
        model.update(*sample(4, ()))
        self.assertFalse(any((model.admitted, model.continuous, model.crowd,
                              model.emitted, model.disputed, model.offsets)))
        result = model.update(*sample(5, score=.1, support=0., risk=.95))
        self.assertFalse(result["continuous"].keep[0])

    def test_two_crops_and_raw_displacement_must_agree(self):
        model = live()
        for t, delta, raw, expected in ((1, 8, 1, 4), (2, 6, 1, 3), (3, 6, -1, 0),
                                        (4, -6, -1, 0), (5, -4, -1, -2)):
            args = sample(t, risk=.25, support=.9)
            rows, _, z, _ = args
            rows[0, [8, 10]] += raw
            z[0, 1:] = rows[0, 2:6] + [delta, 0, delta, 0]
            old = rows.copy()
            result = model.update(*args)
            np.testing.assert_array_equal(rows, old)
            boxes = result[PRIMARY].boxes
            self.assertAlmostEqual(boxes[0, [0, 2]].mean(), 115 + expected)
            np.testing.assert_array_equal(boxes, result["aligned_observed"].boxes)

    def test_compensated_hold_preserves_last_size_plus_width_margin(self):
        forecast = Forecast(np.array([960, 540]), 30, dense=False, compensate=True, hold_size=True)
        for t in (1, 2):
            rows, risk, *_ = sample(t)
            rows[:, 4:6] += (t - 1) * 4
            forecast.update(rows, risk, np.array([True]))
        for t in range(3, 10):
            rows, risk, *_ = sample(t, ())
            pred = forecast.update(rows, risk, np.array([], bool))
            if t == 3:
                np.testing.assert_allclose(pred[0, 3:5] - pred[0, 1:3], [34 * 1.1, 94])
            if t == 9:
                self.assertEqual(len(pred), 0)

    def test_outputs_are_immutable_under_different_suffixes(self):
        first, second = live(), live()
        prefix = [sample(1), sample(2, shift=3.), sample(3, ())]
        stored = [first.update(*args) for args in prefix]
        second_prefix = [second.update(*args) for args in prefix]
        first.update(*sample(4, ()))
        second.update(*sample(4, (7, 8), shift=5.))
        for left, right in zip(stored, second_prefix, strict=True):
            for key in METHODS:
                for field in ("keep", "boxes", "predictions"):
                    np.testing.assert_array_equal(getattr(left[key], field), getattr(right[key], field))

    def test_per_scene_gate_rejects_ties_and_tradeoffs(self):
        old = dict(FP=5, TP=20, FN=4, IDSW=2, Frag=1, IDF1=40., HOTA=35.)
        new = dict(old, FP=4)
        self.assertFalse(per_video({"A": new}, {"A": old}))
        self.assertEqual(per_video({"A": old}, {"A": old}), {"A": ["FP"]})
        for k in ("FN", "IDSW", "Frag", "IDF1", "HOTA"):
            worse = new.copy()
            worse[k] += -1 if k in ("IDF1", "HOTA") else 1
            if k == "FN":
                worse["TP"] -= 1
            self.assertEqual(per_video({"A": worse}, {"A": old}), {"A": [k]})
