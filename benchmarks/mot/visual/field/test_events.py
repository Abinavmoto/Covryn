"""Synthetic one-based MOT inputs and a minimal CLEAR trace."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest

import numpy as np

from .events import compare, interruptions, _match


def row(frame, identity, x, y=40, marked=1):
    return f"{frame},{identity},{x-4},{y-4},10,10,{marked},1,1\n"


class CrossingTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.gt = self.root / "clip/gt/gt.txt"
        self.out = self.root / "model/data/clip.txt"
        for p in (self.gt, self.out):
            p.parent.mkdir(parents=True)
            p.touch()

    def count(self):
        return compare(self.root, self.root, "clip", "model", 100, 100, 20)

    def test_round_trip_and_repeat_across_deadband(self):
        points = [40, 51, 49, 50, 60, 62, 43, 59]
        self.gt.write_text("".join(row(i, 0, x) for i, x in reversed(list(enumerate(points, 1)))))
        self.out.write_text("".join(row(i, 8, x) for i, x in enumerate(points, 1)))
        score = self.count()
        self.assertEqual((score["matched"], score["extra"], score["missed"]), (3, 0, 0))
        self.assertEqual((score["left_to_right_matched"], score["right_to_left_matched"]), (2, 1))

    def test_long_gap_broken_id_and_zero_mark(self):
        self.gt.write_text(row(1, 0, 40) + row(11, 0, 60) + row(12, 0, 40, marked=0))
        self.out.write_text(row(1, 2, 40) + row(12, 2, 60) + row(13, 3, 40))
        self.assertEqual(self.count()["missed"], 1)
        self.assertEqual(self.count()["reported"], 0)
        self.gt.write_text("")
        self.assertEqual(self.count()["reference"], 0)

    def test_duplicate_wrong_direction_and_location(self):
        self.gt.write_text(row(1, 0, 40) + row(2, 0, 60))
        self.out.write_text("".join(row(1, i, x, y) + row(2, i, 100-x, y)
                                    for i, x, y in [(2, 40, 40), (3, 40, 45), (4, 40, 46), (5, 60, 40)]))
        result = self.count()
        self.assertEqual((result["matched"], result["extra"]), (1, 3))
        self.assertEqual((result["duplicate_candidates"], result["unrelated_extra"]), (1, 2))

    def test_time_limit_and_global_assignment(self):
        # The nearest pair consumes the only option for the later crossing.
        gt = np.array([[1, 1., .5], [1, 1.3, .5]])
        reports = np.array([[1, 1.1, .5], [1, .75, .5]])
        self.assertEqual(_match(gt, reports)["matched"], 2)
        reports[1, 1] -= .001
        self.assertEqual(_match(gt, reports)["matched"], 1)

    def test_invalid_reports(self):
        for text in (row(1, 1, 1) * 2, row(1, 0, 2), row(1, 1, float("nan"))):
            self.out.write_text(text)
            with self.assertRaises(ValueError):
                self.count()


class RecoveryTests(unittest.TestCase):
    def test_first_return_censoring_and_annotation_gaps(self):
        keys, ids = [], []
        for person, stream in enumerate(([8, -1, 8, 9], [3, -1, -1, 4],
                                           [9, -1, -1, -1, 9], [8, -1, 8])):
            for t, k in enumerate(stream, 1):
                keys.append((t, person))
                ids.append(k)
        keys.append((5, 3))  # A missing annotation at 4 censors the fourth run.
        ref = SimpleNamespace(keys=np.array(keys), tracker=np.array(ids + [8]))
        self.assertEqual(interruptions(ref, 6), dict(eligible=3, censored=1, same_id=1,
                                                   changed_id=1, still_missing=1, one_frame=1))
