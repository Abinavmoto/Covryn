"""Tiny MOT-format examples for the post-score deletion bounds."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from .limits import limits


class LimitTests(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.gt = self.root / "clip/gt/gt.txt"
        self.source = self.root / "merged/data/clip.txt"
        self.streak = self.root / "streak/data/clip.txt"
        for path in self.gt, self.source, self.streak:
            path.parent.mkdir(parents=True)
        self.gt.write_text("1,0,0,0,10,10,1,1,1\n1,1,5,0,10,10,1,1,1\n")
        self.a = "1,2,2,0,10,10,1,-1,-1,-1\n"
        self.b = "1,3,0,0,10,10,1,-1,-1,-1\n"
        self.source.write_text(self.a + self.b)
        self.streak.write_text(self.b)
        self.ref = SimpleNamespace(keys=np.array([[1, 0], [1, 1]]), tracker=np.array([2, -1]),
                                   status=np.array([1, 0]), counts={"TP": 1, "FP": 1})

    def run_limit(self, oc=1):
        return limits(self.root, self.root, "clip", self.ref, oc)

    def test_reassigning_a_report_cannot_preserve_the_original_match(self):
        # A can reach both labels. B only reaches label 0, already taken by A.
        r = self.run_limit()
        self.assertEqual((r["max_gain_any"], r["free_gain"]), (1, 0))
        self.assertEqual((r["min_drop_any"], r["min_drop_exact"]), (0, 1))
        self.assertEqual((r["min_restore_any"], r["restore_exact"]), (0, 1))
        self.assertEqual((r["streak_source_fp"], r["min_drop_streak_exact"]), (1, 1))
        self.assertEqual(r["withheld"], 1)
        self.assertTrue(self.run_limit(0)["strict_impossible"])

    def test_frames_cannot_lend_each_other_reports(self):
        self.source.write_text(self.a + self.b.replace("1,3,", "2,3,"))
        self.streak.write_text("")
        r = self.run_limit()
        self.assertEqual((r["max_gain_any"], r["min_restore_any"]), (0, 1))
        self.assertEqual((r["withheld"], r["min_drop_streak_exact"]), (2, 0))

    def test_bad_alignment_and_edited_coordinates_fail(self):
        self.streak.write_text(self.b.replace(",10,10,", ",11,10,"))
        with self.assertRaisesRegex(ValueError, "subset"):
            self.run_limit()
        self.streak.write_text(self.a)
        self.ref.status = np.array([0, 1])
        with self.assertRaisesRegex(ValueError, "source trace"):
            self.run_limit()
        self.ref.status = np.array([1, 0])
        self.gt.write_text("1,0,0,0,10,10,1,1,1\n")
        with self.assertRaisesRegex(ValueError, "ground truth"):
            self.run_limit()
