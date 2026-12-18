"""Small MOTChallenge files exercise the same loader and metrics as the full run."""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from benchmarks.mot.evaluate import evaluate


@unittest.skipUnless(find_spec("trackeval"), "requires optional TrackEval")
class EvaluationTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.gt = Path(directory.name) / "train"
        self.tracks = Path(directory.name) / "trackers"

    def sequence(self, name, length, gt_rows, predictions):
        folder = self.gt / name
        (folder / "gt").mkdir(parents=True)
        (folder / "seqinfo.ini").write_text(f"[Sequence]\nseqLength={length}\n")
        (folder / "gt" / "gt.txt").write_text(gt_rows)
        for tracker, rows in predictions.items():
            data = self.tracks / tracker / "data"
            data.mkdir(parents=True, exist_ok=True)
            (data / f"{name}.txt").write_text(rows)

    def test_perfect_and_switched_identity_with_distractor(self):
        first = "1,17,10,10,10,10,1,-1,-1,-1\n1,18,80,80,10,10,1,-1,-1,-1\n"
        self.sequence(
            "pair", 2,
            "1,1,10,10,10,10,1,1,1\n"
            "1,2,80,80,10,10,1,8,1\n"  # Matching class 8 must not count as a false positive.
            "2,1,10,10,10,10,1,1,1\n",
            {
                "stable": first + "2,17,10,10,10,10,1,-1,-1,-1\n",
                "changed": first + "2,19,10,10,10,10,1,-1,-1,-1\n",
            },
        )
        scores = evaluate(self.gt, self.tracks, ["pair"], ["stable", "changed"])
        self.assertEqual(scores["stable"]["pair"], {
            "HOTA": 100, "DetA": 100, "AssA": 100, "MOTA": 100, "IDF1": 100,
            "IDSW": 0, "FP": 0, "FN": 0,
        })
        changed = scores["changed"]["pair"]
        counted = evaluate(self.gt, self.tracks, ["pair"], ["changed"], include_tp=True)
        self.assertEqual(counted["changed"]["COMBINED_SEQ"], dict(changed, TP=2))
        self.assertEqual(changed["IDSW"], 1)
        self.assertEqual(changed["MOTA"], 50)
        self.assertEqual(changed["IDF1"], 50)
        self.assertEqual(changed["DetA"], 100)
        self.assertEqual(changed["AssA"], 50)
        self.assertAlmostEqual(changed["HOTA"], 100 * 0.5**0.5)

    def test_combined_scores_pool_counts_and_preserve_negative_mota(self):
        self.sequence(
            "short", 1, "1,1,10,10,10,10,1,1,1\n",
            {"test": "1,1,80,80,10,10,1,-1,-1,-1\n"},
        )
        self.sequence(
            "long", 2, "1,1,10,10,10,10,1,1,1\n2,1,10,10,10,10,1,1,1\n",
            {"test": "1,1,10,10,10,10,1,-1,-1,-1\n2,1,10,10,10,10,1,-1,-1,-1\n"},
        )
        scores = evaluate(self.gt, self.tracks, ["short", "long"], ["test"],
                          subsets={"long_only": ["long"]})["test"]
        self.assertEqual(scores["long_only"], scores["long"])
        self.assertEqual(scores["short"]["MOTA"], -100)
        pooled = scores["COMBINED_SEQ"]
        self.assertEqual((pooled["FP"], pooled["FN"], pooled["IDSW"]), (1, 1, 0))
        self.assertAlmostEqual(pooled["MOTA"], 100 / 3)
        self.assertAlmostEqual(pooled["IDF1"], 200 / 3)
        self.assertAlmostEqual(pooled["HOTA"], 100 * 0.5**0.5)

    def test_hota_averages_over_iou_thresholds(self):
        # IoU is exactly 0.5. Ten of the nineteen thresholds count the match.
        self.sequence(
            "partial", 1, "1,1,10,10,10,10,1,1,1\n",
            {"test": "1,1,10,10,5,10,1,-1,-1,-1\n"},
        )
        score = evaluate(self.gt, self.tracks, ["partial"], ["test"])["test"]["partial"]
        self.assertAlmostEqual(score["HOTA"], 100 * 10 / 19)
        self.assertEqual(score["MOTA"], 100)
        self.assertEqual(score["IDF1"], 100)
