"""Inputs, frozen analysis and the distinction between review and suppression."""

import json
import unittest

import numpy as np

from .assessment import review
from .budget import Shortlist, coverage
from .experiment import GROUPS, report
from .forecast import Forecast, RESULTS, model_for
from .streams import DEV, frames
from .test_risk import sample


class TrialTests(unittest.TestCase):
    def setUp(self):
        self.models = json.loads((RESULTS / "risk_models.json").read_bytes())

    def test_video_exclusion_survives_a_change_of_detector(self):
        for group in GROUPS.values():
            for name in group:
                fold, model = model_for(name, self.models)
                scenes = [x.split("-")[:2] for x in model["training"]]
                self.assertNotIn(name.split("-")[:2], scenes)
                self.assertEqual(len(scenes), len(DEV) - int(fold != "full"))
        self.models[DEV[0]] = self.models["full"]
        with self.assertRaisesRegex(ValueError, "overlapping"):
            model_for(DEV[0].replace("FRCNN", "DPM"), self.models)

    def test_prefix_with_gap_and_immutable_input(self):
        def run(rows):
            policy = Forecast(100, 100, 25, scored=True, model=self.models["full"])
            rows.flags.writeable = False
            result = []
            for chunk in frames(rows, 4):
                risk, boxes = policy.update(chunk)
                self.assertEqual(len(risk), len(chunk))
                for box in boxes.values():
                    self.assertEqual(box.shape, (len(chunk), 4))
                    self.assertTrue(np.all(box[:, 2:] > box[:, :2]))
                result.append(np.column_stack([risk, *boxes.values()]))
            return result

        a, b = sample(), sample()
        b[-1, [2, 4, 8, 10]] += 45
        for left, right in zip(run(a)[:3], run(b)[:3], strict=True):
            np.testing.assert_array_equal(left, right)

    def test_offline_review_charges_ignored_rows_and_breaks_ties_in_order(self):
        result = review(np.array([.9, .9, .8]), np.array([-1, 0, 1]))
        self.assertEqual(result, dict(n_rows=3, reviewed=1, review_fp=0, original_fp=1))
        with self.assertRaises(ValueError):
            review(np.array([np.nan]), np.array([0]))

    def test_live_quota_can_never_spend_a_future_frame(self):
        state = Shortlist(3)
        for scores, chosen in [([.9, .8], []), ([], []), ([.1, .2, .2], [1]), ([.4], [0])]:
            np.testing.assert_array_equal(state.update(np.asarray(scores)), chosen)
        result = coverage(sample(), np.array([.1, .9, .8, .2]), np.array([1, -1, 0, 1]), 4, 2)
        self.assertEqual(result, dict(reviewed=2, fp=0, tp=1, ignored=1, random_expected_fp=0.))

    def test_archived_comparisons_and_audit_cross_checks(self):
        for group in GROUPS:
            saved = json.loads((RESULTS / (group + ".json")).read_bytes())
            diag = saved["joint_vs_original"]
            data = (group, saved["sequences"], saved["scores"], diag)
            fresh = report(*data)
            self.assertEqual(fresh["failures"], saved["failures"])
            self.assertEqual(fresh["ocsort"], saved["ocsort"])
            diag["COMBINED_SEQ"]["paired"]["lost"] += 1
            with self.assertRaisesRegex(ValueError, "Paired audit"):
                report(*data)
