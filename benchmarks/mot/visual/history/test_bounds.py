"""Synthetic one-based MOT rows for the offline edge correction bound."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from .bounds import _max_matches, bounds


class BoundTests(unittest.TestCase):
    def test_edge_limits_and_ties(self):
        box = np.array([[5., 8., 15., 28.]])
        self.assertEqual(_max_matches(box, np.array([[5., 8., 10., 28.]]), 0), 1)
        inside = np.array([[6., 9., 10.5, 27.]])
        # The best possible box at 5% is 9 by 18. The label fills exactly half.
        self.assertEqual(_max_matches(box, inside, 0), 0)
        self.assertEqual(_max_matches(box, inside, .05), 1)
        self.assertEqual(_max_matches(box, np.array([[6., 9., 10.49, 27.]]), .05), 0)
        self.assertEqual(_max_matches(box, np.array([[6., 9., 10.49, 27.]]), .1), 1)
        self.assertEqual(_max_matches(box, np.array([[4., 6., 16., 46.]]), .1), 1)
        with self.assertRaises(ValueError):
            _max_matches(box, inside, .5)

    def test_maximum_cardinality_and_no_double_credit(self):
        # Report 1 can take either label, report 2 only the first.
        boxes = np.array([[2., 0., 12., 10.], [0., 0., 10., 10.]])
        truth = np.array([[0., 0., 10., 10.], [5., 0., 15., 10.]])
        self.assertEqual(_max_matches(boxes, truth, 0), 2)
        self.assertEqual(_max_matches(boxes, truth[:1], 0), 1)
        self.assertEqual(_max_matches(boxes[:1], truth, 0), 1)
        self.assertEqual(_max_matches(boxes, truth[:0], 0), 0)

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.name = "dancetrack0000"
        self.gt = self.root / self.name / "gt" / "gt.txt"
        self.source = self.root / "merged" / "data" / (self.name + ".txt")
        for path in (self.gt, self.source):
            path.parent.mkdir(parents=True)
        self.source.write_text("1,1,6,9,10,20,1,-1,-1,-1\n")
        self.gt.write_text("1,0,7,10,4.5,18,1,1,1\n")

    def test_frame_local_budget_and_ignored_people(self):
        args = self.root, self.root, self.name
        self.assertEqual(bounds(*args), {"0%": 1, "5%": 0, "10%": 0})
        self.gt.write_text("1,0,6,9,10,20,0,1,1\n2,0,6,9,10,20,1,1,1\n")
        self.assertEqual(bounds(*args), {"0%": 1, "5%": 1, "10%": 1})
        self.source.write_text("")
        self.assertEqual(bounds(*args), {"0%": 0, "5%": 0, "10%": 0})

    def test_invalid_data_does_not_silently_enter_bound(self):
        args = self.root, self.root, self.name
        good = self.source.read_text()
        for doc in (good * 2, "1,1,0,0,1,0,1", "0,1,1,1,1,1,1", "1,1,1,nan,1,1,1",
                    "1,1.5,1,1,1,1,1", "1,1,1"):
            self.source.write_text(doc)
            with self.subTest(doc=doc), self.assertRaises(ValueError):
                bounds(*args)
        self.source.write_text(good)
        self.gt.write_text("1,0,6,9,10,20,1,8,1\n")
        with self.assertRaisesRegex(ValueError, "distractors"):
            bounds(*args)
