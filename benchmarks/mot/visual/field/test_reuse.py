"""Check alternate trackers and event corroboration independently of the dataset."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from .confirm_events import support
from .controls import LOCK
from .reuse import pairs


class ReuseTests(unittest.TestCase):
    def test_pairs_reserve_each_eligible_box_once(self):
        boxes = np.array([[0., 0., 10., 10.], [2., 0., 12., 10.]])
        a, b = pairs(boxes, boxes[:1])
        self.assertEqual((a.tolist(), b.tolist()), ([0], [0]))
        left, right = pairs(boxes, boxes[:0])
        self.assertEqual((len(left), len(right)), (0, 0))

    def test_corroboration_uses_two_observations_of_the_same_supporting_id(self):
        with TemporaryDirectory() as folder:
            a, b = Path(folder) / "cov.txt", Path(folder) / "byte.txt"
            data = "1,8,10,10,20,20,1,-1,-1,-1\n2,8,11,10,20,20,1,-1,-1,-1\n"
            a.write_text(data)
            b.write_text(data.replace(",8,", ",21,"))
            events = [((1, 8), (2, 8))]
            self.assertEqual(support(a, b, events, 2).tolist(), [True])
            b.write_text(data.replace("1,8,", "1,21,"))
            self.assertEqual(support(a, b, events, 2).tolist(), [False])

    def test_followups_align_with_locked_source(self):
        def read(key):
            return json.loads((Path(__file__).parent / "results" / (key + ".json")).read_bytes())
        base = read("holdout")
        for key in ("reuse", "controls", "confirm_events"):
            result = read(key)
            self.assertEqual(result["manifest_sha256"], LOCK)
            for values in result["events"].values():
                for name, counts in values.items():
                    original = base["events"]["merged"][name]
                    self.assertEqual(counts["reference"], original["reference"])
                    if key == "confirm_events":
                        self.assertEqual(counts["reported"] + counts["sent_to_review"],
                                         original["reported"])
        self.assertEqual(base["scores"]["ocsort"], read("controls")["scores"]["ocsort"])
