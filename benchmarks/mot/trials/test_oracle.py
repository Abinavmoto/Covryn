"""Synthetic controls for the frozen-row geometric and score ceilings."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from . import oracle


class OracleTests(unittest.TestCase):
    def test_history_ignores_distractors_and_separates_ids(self):
        ids = np.array([3, 4, 3, 4, 3, 4, 3, 3, 3])
        status = np.array([0, -1, 1, 0, 0, 0, -1, 1, 0])
        self.assertEqual(oracle.history(ids, status),
                         dict(never_hit=2, before_first=1, after_last=1, between_hits=1))

    def test_pooled_cutoff_keeps_equal_scores(self):
        a = ({"FP": 2}, 0.5, np.array([0.2, 0.5]))
        b = ({"FP": 1}, 0.2, np.array([0.1]))
        self.assertEqual(oracle.summarize([a])["removable_fp"], 1)
        self.assertEqual(oracle.summarize([a, b]), dict(FP=3, min_tp_score=0.2, removable_fp=1))

    def test_segment(self):
        gt = np.array([[0., 0., 1., 1.]])
        # Moving past a target, tangent endpoint, no target, no overlap.
        a, b = np.array([-4., 0., -3., 1.]), np.array([1., 0., 2., 1.])
        self.assertEqual(oracle.overlap(a, b, gt), (False, True))
        half = np.array([0., 0., 0.5, 1.])
        self.assertEqual(oracle.overlap(half, half, gt), (True, True))
        self.assertEqual(oracle.overlap(a, b, gt[:0]), (False, False))
        self.assertEqual(oracle.overlap(a, a, gt), (False, False))
        # A quadratic peak strictly between breakpoints. Neither endpoint
        # nor the midpoint reaches half the target's area.
        c, d = np.array([0., 0., 0.3, 1.]), np.array([0., 0., 1., 0.49])
        self.assertEqual(oracle.overlap(c, d, gt), (False, True))
        self.assertEqual(oracle.overlap(d, c, gt), (False, True))

    def test_reads_rounded_mot_endpoint_and_converts_raw_box(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            name = "example"
            path = root / "original/data/example.txt"
            gt = root / "MOT17/train/example/gt/gt.txt"
            path.parent.mkdir(parents=True)
            gt.parent.mkdir(parents=True)
            path.write_text("1,1,1,1,5,10\n2,1,1,1,4,10\n3,1,1,1,10,10\n")
            gt.write_text("".join(f"{f},1,1,1,10,10,1,1\n" for f in (1, 2, 3)))
            np.save(root / "example.status.npy", [0, 0, 1])
            rows = np.zeros((3, 13))
            rows[:, :2] = [[1, 1], [2, 1], [3, 1]]
            rows[0, 2:6] = [0, 0, 4.9999996, 10]
            rows[:, 8:12] = [[0, 0, 4, 10], [0, 0, 5, 10], [0, 0, 10, 10]]
            meta = dict(output_sha256={"original": oracle.file_hash(path)},
                        labels_sha256=oracle.file_hash(gt))
            run = dict(sequences={name: meta}, scores={"original": {name: dict(TP=1, FP=2)}})
            with patch.object(oracle, "archive", return_value=run), \
                    patch.object(oracle, "load", return_value=(10, 10, 1, rows)):
                stats, _, _ = oracle.diagnose(root, root, "frcnn", name)
                self.assertEqual(stats["endpoint_fp"], 2)
                rows[0, 1] = 2
                with self.assertRaisesRegex(ValueError, "Baseline rows"):
                    oracle.diagnose(root, root, "frcnn", name)
