"""Small fixtures for the post-score diagnostic and consistency checks on saved results."""

from hashlib import sha256
import json
from pathlib import Path
import unittest

import numpy as np

from .capacity import compare_reports, frame_limits
from .policy import METHODS, PRIMARY
from .score import POOLED, target_failures


HERE = Path(__file__).parent


def read(name):
    return json.loads((HERE / "results" / (name + ".json")).read_bytes())


class ResultTests(unittest.TestCase):
    def test_unused_detections_cannot_reuse_a_label(self):
        labels = np.array([[0, 0, 10, 10], [20, 0, 30, 10]])
        det = np.array([[1, 0, 0, 10, 10, .9], [1, 1, 0, 10, 10, .8],
                        [1, 20, 0, 30, 10, .25], [1, 21, 0, 30, 10, .1]])
        rows = np.zeros((1, 13))
        rows[:, 8:12] = det[:1, 1:5]
        counts = frame_limits(rows, det, labels, np.array([False, True]), np.array([False]))
        self.assertEqual(counts["unused"], 3)
        self.assertEqual(counts["raw_ceiling"], 2)
        self.assertEqual(counts["extra_unedited"], 1)
        self.assertEqual(counts["extra_above_quarter"], 0)

    def test_measure_detector_overlap_separately_from_displayed_box(self):
        gt = np.array([[0, 0, 10, 10]])
        obs = np.zeros((1, 13))
        obs[:, 2:6] = [0, 0, 4, 10]
        obs[:, 8:12] = [0, 0, 5, 10]
        det = np.array([[1, 0, 0, 5, 10, .6]])
        counts = frame_limits(obs, det, gt, np.array([True]), np.array([True]))
        self.assertEqual(counts["fp_detector_below_half"], 0)
        self.assertEqual(counts["fp_narrow_detector_near_unmatched_label"], 1)
        self.assertEqual(counts["extra_unedited"], 0)

    def test_shared_rows_can_have_different_match_outcomes(self):
        det = np.array([[1, 0, 0, 10, 10, .9], [1, 20, 0, 30, 10, .5]])
        obs = np.zeros((2, 13))
        obs[:, 8:12] = det[:, 1:5]
        oc = np.array([[1, 0, 0, 10, 10, 8]])
        counts = compare_reports(obs, oc, det, [True, False], {(1, 8)})
        self.assertEqual(counts, {"shared_source_fp": 1, "shared_oc_tp": 1,
                                  "only_source_low_tp": 1})

    def test_locked_capacity_totals(self):
        locked = sha256((HERE / "frozen.json").read_bytes()).hexdigest()
        study, bounds = read("holdout"), read("capacity")
        for result in study, bounds:
            self.assertEqual(result["manifest_sha256"], locked)
        for k, value in bounds["combined"].items():
            self.assertEqual(value, sum(v.get(k, 0) for v in bounds["sequences"].values()))
        for name, row in bounds["sequences"].items():
            src = study["scores"]["merged"][name]
            self.assertEqual(row["source_matches"], src["TP"])
            self.assertEqual(row["source_fp"], src["FP"])
            self.assertEqual(row["detections"], row["reports"] + row["unused"])
            self.assertLessEqual(row["extra_unedited"], src["FN"])
        self.assertEqual(bounds["required_for_67"],
                         (67 * bounds["combined"]["appearances"] + 99) // 100)

    def test_scores_and_identity_changes_reconcile(self):
        for split in ("development", "holdout"):
            data = read(split)
            scores, paired = data["scores"], data["paired"]
            self.assertEqual(set(scores), set(METHODS))
            self.assertEqual(data["primary"], PRIMARY)
            self.assertEqual(data["lookahead"], 0)
            self.assertEqual(data["failures"], target_failures(scores, paired))
            self.assertEqual(data["passed"], not any(data["failures"][PRIMARY].values()))
            for method, values in scores.items():
                for key in ("FP", "FN", "TP", "IDSW", "Frag"):
                    self.assertEqual(values[POOLED][key],
                                     sum(row[key] for n, row in values.items() if n != POOLED))
                for name, row in values.items():
                    src = scores["merged"][name]
                    self.assertEqual(src["TP"] + src["FN"], row["TP"] + row["FN"])
                    if method in paired:
                        pair = paired[method][name]
                        self.assertEqual(pair["retained"] + pair["lost"], src["TP"])
                        self.assertEqual(pair["retained"] + pair["gained"], row["TP"])
                        self.assertEqual(pair["retained"], pair["same_id"] + pair["changed_id"])
