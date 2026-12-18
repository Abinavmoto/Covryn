"""Check published totals against per-video results, with no external dataset."""

import json
import unittest

from ...run import file_hash
from ..compare import POOLED
from .plot import chart
from .policy import METHODS, PRIMARY
from .replay import HERE, specs


def result(name):
    return json.loads((HERE / "results" / (name + ".json")).read_bytes())


class ResultTests(unittest.TestCase):
    def test_complete_public_scores_and_common_denominators(self):
        for split in ("development", "holdout"):
            data = result(split)
            names = set(specs(split))
            scores = data["scores"]
            self.assertEqual(data["primary"], PRIMARY)
            self.assertEqual(set(scores), set(METHODS))
            for rows in scores.values():
                self.assertEqual(set(rows), names | {POOLED})
                for field in ("TP", "FN", "FP", "IDSW", "Frag"):
                    self.assertEqual(sum(rows[n][field] for n in names), rows[POOLED][field])
                for key, row in rows.items():
                    base = scores["merged"][key]
                    self.assertEqual(row["TP"] + row["FN"], base["TP"] + base["FN"])
            self.assertEqual(result(split + "-neighbours")["source"], scores["merged"])

    def test_report_links_to_locked_detections_and_unmodified_chart(self):
        data = result("holdout")
        lock = file_hash(HERE / "frozen.json")
        self.assertEqual(data["manifest_sha256"], lock)
        self.assertEqual(result("diagnosis")["manifest_sha256"], lock)
        self.assertEqual((HERE / "tradeoffs.svg").read_text(), chart(data["scores"]))
        for name, record in data["attribution"].items():
            for key, row in record["counts"].items():
                self.assertEqual(row["shared_candidate_TP"] + row["shared_candidate_FP"],
                                 row["shared_ocsort_TP"] + row["shared_ocsort_FP"])
                for method, side in ((key, "candidate"), ("ocsort", "ocsort")):
                    count = data["scores"][method][name]["FP"]
                    self.assertEqual(sum(v for k, v in row.items() if k.endswith(side + "_FP")), count)
                    self.assertEqual(sum(data["best_overlap"][name][method].values()), count)
