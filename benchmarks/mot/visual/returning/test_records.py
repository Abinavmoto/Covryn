"""Check the published evidence without downloading any video or weights."""

from hashlib import sha256
import json
import unittest

from ..compare import POOLED
from .extract import HERE
from .policy import METHODS, PRIMARY
from .replay import GROUPS, specs


class FrozenRecords(unittest.TestCase):
    def test_manifests_and_paired_scores(self):
        lock = json.loads((HERE / "lock.json").read_bytes())
        for group in GROUPS:
            with self.subTest(group=group):
                root = HERE / "results"
                report = json.loads((root / (group + ".json")).read_bytes())
                labels = json.loads((root / (group + "_diagnosis.json")).read_bytes())
                self.assertTrue(labels["post_hoc"])
                self.assertEqual(labels["group"], group)
                self.assertEqual(report["primary"], PRIMARY)
                self.assertEqual(report["lookahead"], 0)
                manifest = {k: report[k] for k in ("group", "detector", "ocsort",
                                                    "models_sha256", "sequences")}
                raw = json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode("ascii")
                self.assertEqual(sha256(raw).hexdigest(), lock[group])
                self.assertEqual(report["manifest_sha256"], lock[group])
                self.assertEqual(sha256((HERE / "calibration.json").read_bytes()).hexdigest(),
                                 report["models_sha256"])
                self.assertEqual(set(report["scores"]), {*METHODS, "ocsort"})
                self.assertEqual(set(report["sequences"]), set(specs(group)))
                for name in [*specs(group), POOLED]:
                    stats = labels["false_positives"][name]
                    original = report["scores"]["merged"][name]
                    for key, scenes in report["scores"].items():
                        row = scenes[name]
                        self.assertEqual(row["TP"] + row["FN"], original["TP"] + original["FN"])
                        if key in stats:
                            self.assertEqual(sum(stats[key].values()), row["FP"])
                        if key in report["paired"]:
                            paired = report["paired"][key][name]
                            self.assertEqual(original["TP"] - paired["lost"] + paired["gained"],
                                             row["TP"])
                    reentry = report["returns"][name]
                    ids = labels["return_identity"][name]
                    self.assertEqual(sum(ids.values()), reentry["returns"])
                    self.assertEqual(ids["same"] + ids["different"] + ids["unknown"],
                                     reentry["accepted_TP"])
                    self.assertEqual(ids["false"], reentry["accepted_FP"])
                    self.assertEqual(ids["ignored"], reentry["accepted_ignored"])
                    self.assertEqual(stats["source"]["forecast"], reentry["forecast_FP"])
                    self.assertEqual(stats["source"]["returning"], reentry["accepted_FP"])
                    self.assertEqual(sum(stats["source"].values()), report["scores"][PRIMARY][name]["FP"])
