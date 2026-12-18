"""Checks on the committed evaluation and practical diagnostics, without videos."""

import json
from pathlib import Path
import unittest

import numpy as np

from ...run import file_hash
from .diagnose import classify, paired_indices
from .policy import METHODS, PRIMARY
from .score import POOLED, target_failures


HERE = Path(__file__).parent


def read(name):
    return json.loads((HERE / "results" / (name + ".json")).read_bytes())


class ResultTests(unittest.TestCase):
    def test_scores(self):
        for split in ("development", "holdout"):
            result = read(split)
            self.assertEqual(result["primary"], PRIMARY)
            self.assertEqual(result["lookahead"], 0)
            self.assertEqual(set(result["scores"]), set(METHODS))
            scores, paired = result["scores"], result["paired"]
            self.assertEqual(target_failures(scores, paired), result["failures"])
            self.assertEqual(result["passed"], not any(result["failures"][PRIMARY].values()))
            for method, data in scores.items():
                for k in ("FP", "FN", "TP", "IDSW", "Frag"):
                    self.assertEqual(data[POOLED][k], sum(r[k] for n, r in data.items() if n != POOLED))
                for name, row in data.items():
                    original = scores["merged"][name]
                    self.assertEqual(row["TP"] + row["FN"], original["TP"] + original["FN"])
                    if method in paired:
                        counts = paired[method][name]
                        self.assertEqual(counts["retained"] + counts["lost"], original["TP"])
                        self.assertEqual(counts["retained"] + counts["gained"], row["TP"])
                        self.assertEqual(counts["same_id"] + counts["changed_id"], counts["retained"])

    def test_event_and_recovery_totals(self):
        for split in ("development", "holdout"):
            result = read(split)
            for method in METHODS:
                for name, counts in result["events"][method].items():
                    self.assertEqual(counts["reference"], counts["matched"] + counts["missed"])
                    self.assertEqual(counts["reported"], counts["matched"] + counts["extra"])
                    gap = result["gaps"][method][name]
                    self.assertEqual(gap["eligible"],
                                     gap["same_id"] + gap["changed_id"] + gap["still_missing"])

    def test_diagnostic_alignment(self):
        results = read("holdout")
        diagnostic = read("diagnosis")
        self.assertEqual(results["manifest_sha256"], file_hash(HERE / "frozen.json"))
        self.assertEqual(diagnostic["manifest_sha256"], results["manifest_sha256"])
        for method, items in diagnostic["endpoints"].items():
            for name, counts in items.items():
                for k in ("extra", "missed"):
                    self.assertEqual(sum(counts[k].values()), results["events"][method][name][k])
        self.assertEqual(diagnostic["source_detector_rows"]["source_fp"],
                         results["scores"]["merged"][POOLED]["FP"])

    def test_only_unpaired_events_enter_diagnostics(self):
        event = np.array([[1, 0, .5], [-1, 1, .6], [-1, 2, .5]])
        left, right = paired_indices(event[:1], event)
        self.assertEqual((left, right), ({0}, {0}))
        out = classify(event, [(1, 2), (3, 4), (5, 6)], right, {3: 0, 4: 7, 5: 0})
        self.assertEqual(out, dict(same=0, different=1, one_missing=1, both_missing=0))
