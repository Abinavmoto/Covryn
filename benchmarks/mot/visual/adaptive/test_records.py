"""Offline consistency checks of the trial and the post-hoc breakdown."""

from hashlib import sha256
import json
import unittest

import numpy as np

from ...run import file_hash
from ..compare import POOLED
from ..returning.calibrate import MODEL
from .diagnose import changes
from .features import DEV, GROUPS, HELD, HERE, specs
from .learned import WEIGHTS
from .policy import METHODS, PRIMARY
from .score import criteria


class EvidenceTests(unittest.TestCase):
    def test_manifests_controls_and_gates(self):
        lock = json.loads((HERE / "lock.json").read_bytes())
        self.assertEqual(lock["primary"], PRIMARY)
        for group in GROUPS:
            with self.subTest(group=group):
                data = json.loads((HERE / "results" / (group + ".json")).read_bytes())
                record = {key: data[key] for key in (
                    "group", "primary", "detector", "ocsort", "weights_sha256",
                    "risk_sha256", "sources_sha256", "sequences")}

                def digest(value):
                    raw = json.dumps(value, sort_keys=True, separators=(",", ":"))
                    return sha256(raw.encode("ascii")).hexdigest()

                self.assertEqual(digest(specs(group)), record["sources_sha256"])
                self.assertEqual(record["weights_sha256"], file_hash(WEIGHTS))
                self.assertEqual(record["risk_sha256"], file_hash(MODEL))
                self.assertEqual(record["primary"], PRIMARY)
                self.assertEqual(data["development"], group in DEV)
                self.assertEqual(data["lookahead"], 0)
                self.assertEqual(digest(record), data["manifest_sha256"])
                self.assertEqual(set(record["sequences"]), set(specs(group)))
                scores = data["scores"]
                self.assertEqual(criteria(scores, data["paired"]), data["failures"])
                self.assertEqual(set(scores), {*METHODS, "ocsort"})
                if group in HELD:
                    self.assertEqual(digest(record), lock[group])
                else:
                    old = HERE.parent / "returning/results" / (group + ".json")
                    previous = json.loads(old.read_bytes())
                    for control in ("merged", "combined", "ocsort"):
                        self.assertEqual(scores[control], previous["scores"][control])
                for name in (*specs(group), POOLED):
                    for ref, rows in data["primary_vs"].items():
                        old = scores[ref][name]["TP"]
                        self.assertEqual(old + rows[name]["gained"] - rows[name]["lost"],
                                         scores[PRIMARY][name]["TP"])

    def test_same_observations_and_false_positive_partitions(self):
        root = HERE / "results"
        for group in HELD:
            data = json.loads((root / (group + ".json")).read_bytes())
            extra = json.loads((root / (group + "_diagnosis.json")).read_bytes())
            self.assertTrue(extra["post_hoc"])
            self.assertEqual(extra["group"], group)
            for name, hist in extra["counts"].items():
                for key in ("ocsort", "unchanged_box", PRIMARY):
                    self.assertEqual(sum(hist[key].values()), data["scores"][key][name]["FP"])
                if name != POOLED:
                    row = data["sequences"][name]
                    for key in ("unchanged_box", "learned", "unrestricted", PRIMARY):
                        self.assertEqual(row["stats"][key]["predictions"], 0)
                        self.assertEqual(row["crops"] - row["stats"][key]["withheld"],
                                         hist["coordinates"]["reports"])

    def test_changed_row_keys_are_rejected(self):
        raw = dict(tracker_ids=[np.array([3])], tracker_dets=[np.ones((1, 4))])
        with self.assertRaises(ValueError):
            changes(raw, dict(raw, tracker_ids=[np.array([8])]))
