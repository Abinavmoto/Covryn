"""Synthetic report attribution with independently numbered trackers."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from .attribution import compare


class AttributionTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.target = Path(folder.name)
        self.data = {
            "det": np.array([[1, 10, 5, 20, 30, .6], [1, 25, 5, 35, 30, .9],
                             [3, 10, 5, 20, 30, .5], [3, 25, 5, 35, 30, .8]]),
            "rows": np.array([[1, 8, 11, 5, 21, 30, 1, .6, 10, 5, 20, 30, 2],
                              [3, 8, 13, 5, 23, 30, 1, .5, 10, 5, 20, 30, 4],
                              [3, 5, 26, 5, 36, 30, 1, .8, 25, 5, 35, 30, 5]]),
            "ocsort": np.array([[1, 25, 5, 35, 30, 8], [1, 10.0000002, 5, 20, 30, 9]]),
        }
        self.runs = {}
        self.save("ocsort", [(1, 8), (1, 9)], [0, 1])
        self.save("merged", [(1, 8), (3, 8), (3, 5)], [0, 1, 1])
        self.save("history", [(1, 8), (3, 5)], [1, 0])

    def save(self, method, ids, status):
        path = self.target / method / "data" / "clip.txt"
        path.parent.mkdir(exist_ok=True, parents=True)
        path.write_text("".join(f"{t},{i},1,1,1,1,1,-1,-1,-1\n" for t, i in ids), encoding="ascii")
        counts = dict(TP=status.count(1), FP=status.count(0))
        self.runs[method] = SimpleNamespace(status=np.array(status), counts=counts)

    def report(self):
        return compare(self.data, dict(frames=3), self.target, "clip", self.runs)

    def test_independent_ids_empty_frame_and_changed_outcomes(self):
        report = json.loads(json.dumps(self.report()))
        self.assertEqual((report["detections"], report["strong"]), (4, 3))
        src, test = (report["counts"][k] for k in ("merged", "history"))
        self.assertEqual(src["shared_ocsort_TP"], 1)
        self.assertEqual(src["shared_candidate_FP"], 1)
        self.assertEqual(src["source_only_low_candidate_TP"], 1)
        self.assertEqual(test["shared_candidate_TP"], 1)
        self.assertEqual(test["source_only_high_candidate_FP"], 1)
        self.assertEqual(test["source_only_low_candidate_TP"], 0)
        self.assertEqual(test["ocsort_only_ocsort_FP"], 1)

    def test_totals_checked_against_trace(self):
        self.runs["history"].counts["TP"] += 1
        with self.assertRaisesRegex(ValueError, "Attribution mismatch"):
            self.report()

    def test_ambiguous_input_or_unlinked_report_rejected(self):
        det = self.data["det"]
        self.data["det"] = np.vstack((det[0], det))
        with self.assertRaisesRegex(ValueError, "ambiguous"):
            self.report()
        self.data["det"] = det
        self.save("history", [(2, 8)], [1])
        with self.assertRaisesRegex(ValueError, "without a linked"):
            self.report()
