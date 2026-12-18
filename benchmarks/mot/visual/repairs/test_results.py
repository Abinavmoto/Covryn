"""Check the recorded decisions and the signal hidden by pooled scores."""

import json
from pathlib import Path
import unittest

from ..compare import POOLED, decision, references
from ...run import SEQUENCES, file_hash
from .experiment import preservation, totals
from .policy import METHODS


class ReportTests(unittest.TestCase):
    def test_frozen_evaluation(self):
        folder = Path(__file__).with_name("results")
        for group in ("frcnn", "MOT20-01", "MOT20-02"):
            with self.subTest(group=group):
                report = json.loads((folder / f"{group}.json").read_bytes())
                names = SEQUENCES if group == "frcnn" else [group]
                prior = folder.parents[1] / "results" / f"{group}_confirm.json"
                self.assertEqual(file_hash(prior), report["confirmation_sha256"])
                original, control = references(names)
                self.assertEqual(original, report["baseline"])
                self.assertEqual(control, report["ocsort"])
                scores = report["scores"]
                gates = decision(scores, original, control)
                self.assertEqual(set(scores), set(METHODS))
                for key in METHODS:
                    paired = report["paired"][key]
                    self.assertEqual(totals(paired, names), paired[POOLED])
                    gates[key]["preservation"] = preservation(paired[POOLED])
                    if key + "_observed" in scores:
                        gates[key]["without_predictions"] = gates[key + "_observed"]["vs_merged"]
                    for name in names:
                        p = paired[name]
                        self.assertEqual(p["cohort"], report["diagnosis"][name]["cohort"])
                        self.assertEqual(p["same_id"] + p["changed_id"] + p["lost"], original[name]["TP"])
                        self.assertEqual(p["retained"] + p["gained"], scores[key][name]["TP"])
                        self.assertEqual(p["added_Frag"] - p["removed_Frag"],
                                         scores[key][name]["Frag"] - original[name]["Frag"])
                        stats = report["sequences"][name][key]
                        self.assertEqual(stats["predicted"], sum(stats["prediction_" + col]
                                         for col in ("TP", "FP", "ignored")))
                self.assertEqual(gates, report["failures"])
                cautious = report["paired"]["cautious"][POOLED]
                self.assertEqual(cautious["restored_triplets"],
                                 {"frcnn": 355, "MOT20-01": 76, "MOT20-02": 495}[group])
                self.assertFalse(preservation(cautious))
                if group == "frcnn":
                    self.assertFalse(gates["disputed"]["vs_ocsort"])
                    self.assertFalse(gates["disputed"]["vs_merged"])
                    self.assertTrue(gates["disputed"]["preservation"])
                    self.assertTrue(gates["disputed"]["without_predictions"])
