"""Cross-check the published tables and freeze without any data downloads."""

import json
from pathlib import Path
import unittest

from ..compare import POOLED
from ..repairs.experiment import totals
from .policy import PRIMARY
from .replay import GROUPS
from .score import LOCK, per_video

RESULTS = Path(__file__).with_name("results")


def result(name):
    return json.loads((RESULTS / (name + ".json")).read_bytes())


class ArchivedTests(unittest.TestCase):
    def test_counts_and_nonpromotion(self):
        for group, (_, names) in GROUPS.items():
            run = result(group)
            self.assertEqual(run["manifest_sha256"], LOCK[group])
            self.assertEqual(run["lookahead"], 0)
            self.assertEqual(run["primary"], PRIMARY)
            self.assertEqual(set(names), set(run["sequences"]))
            scores = run["scores"]
            for method, rows in run["paired"].items():
                self.assertEqual(totals(rows, names), rows[POOLED])
                for n in [*names, POOLED]:
                    delta = scores[method][n]["TP"] - scores["merged"][n]["TP"]
                    self.assertEqual(delta, rows[n]["gained"] - rows[n]["lost"])
                for key in ("merged", "ocsort"):
                    self.assertEqual(per_video(scores[method], scores[key]),
                                     run["failures"][method]["video_vs_" + key])
            self.assertTrue(any(run["failures"][PRIMARY].values()))
        dev = result("frcnn")["paired"][PRIMARY][POOLED]
        self.assertEqual((dev["majority_restored"], dev["disputed_restored"]), (355, 13))
        self.assertEqual((dev["isolated"], dev["isolated_vs_disputed"]), (0, 0))

    def test_source_partition_conserves_both_trackers_totals(self):
        split = result("partition")
        scores = result("mot15")["scores"]
        for outcome in ("FP", "TP"):
            for method in (PRIMARY, "ocsort"):
                shared = split[f"{method}_shared_{outcome}"]
                unique = split[f"{method}_unique_{outcome}"]
                predicted = split[f"forecast_{outcome}"] if method == PRIMARY else 0
                self.assertEqual(shared + unique + predicted, scores[method][POOLED][outcome])
            self.assertEqual(sum(split[f"oc_withheld_{k}_{outcome}"]
                                 for k in ("initial", "resumed", "low_score")),
                             split[f"{PRIMARY}_unique_{outcome}"])

    def test_followups_keep_the_same_people_and_frames(self):
        for group, control in result("width").items():
            self.assertEqual(control["manifest_sha256"], LOCK[group])
            for name, row in control["scores"].items():
                old = result(group)["scores"]["merged"][name]
                self.assertEqual(row["TP"] + row["FN"], old["TP"] + old["FN"])
        for name, row in result("sensitivity")["scores"][PRIMARY].items():
            old = result("mot15")["scores"]["merged"][name]
            self.assertEqual(row["TP"] + row["FN"], old["TP"] + old["FN"])
