"""Calibration must never train on a video's own labels during development."""

import json
import unittest

import numpy as np

from ..repairs.test_policy import sample
from .calibrate import Calibrator, Design, FEATURES, MODEL, report, train


class CalibrationTests(unittest.TestCase):
    def test_gap_resets_visual_history_and_records_return(self):
        state = Design(960, 540, 30)
        initial = state.update(*sample(1, support=.8))
        next_frame = state.update(*sample(2, support=.2))
        self.assertEqual(state.update(*sample(3, ())).shape, (0, len(FEATURES)))
        returned = state.update(*sample(4, support=.2))
        prior = FEATURES.index("previous_support")
        self.assertEqual(initial[0, prior], next_frame[0, prior])
        self.assertLess(returned[0, prior], next_frame[0, prior])
        self.assertEqual(returned[0, FEATURES.index("returning")], 1.)
        self.assertEqual(returned[0, FEATURES.index("first")], 0.)

    def test_empty_frame_abstentions_and_invalid_rows(self):
        model = dict(features=list(FEATURES), coefficients=[0.] * len(FEATURES), intercept=0.)
        live = Calibrator(960, 540, 30, model)
        np.testing.assert_array_equal(live.update(*sample(1, risk=0.)), [.5])
        self.assertEqual(live.update(*sample(2, ())).shape, (0,))
        np.testing.assert_array_equal(live.update(*sample(3, risk=1.)), [.5])
        with self.assertRaises(ValueError):
            live.update(*sample(4, risk=np.nan))
        args = sample(4)
        args[0][0, 6] = 0
        with self.assertRaises(ValueError):
            live.update(*args)
        with self.assertRaises(ValueError):
            Calibrator(960, 540, 30, dict(model, features=list(reversed(FEATURES))))

    def test_excluded_labels_cannot_change_fold_fit(self):
        rows = np.zeros((4, len(FEATURES)))
        rows[:, 0] = [-1., -.5, .5, 1.]
        y = np.array([0., 0., 1., 1.])
        risk = np.array([.1, .3, .4, .8])
        data = {k: (rows, y, risk) for k in ("a", "b", "c")}
        fits = train(data)["models"]
        data["a"] = (rows, 1. - y, risk)
        changed = train(data)["models"]
        self.assertEqual(fits["a"], changed["a"])
        self.assertNotEqual(fits["full"], changed["full"])

    def test_cutoffs_refer_to_distinct_populations(self):
        result = report(np.array([0., 0., 1., 1.]), np.array([.2, .5, .8, .9]))
        self.assertEqual(result["fp_recall_at_0.5"], 1.)
        self.assertEqual(result["tp_retained_at_0.5"], .5)
        self.assertEqual(result["fp_recall_at_0.9"], .5)
        self.assertEqual(result["tp_retained_at_0.9"], 1.)

    def test_serialized_folds(self):
        saved = json.loads(MODEL.read_bytes())
        scenes = set(saved["arrays_sha256"])
        self.assertEqual(set(saved["models"]), scenes | {"full"})
        for key, model in saved["models"].items():
            self.assertEqual(set(model["training"]), scenes - {key})
            live = Calibrator(960, 540, 30, model)
            self.assertTrue(np.isfinite(live.update(*sample(1))).all())
