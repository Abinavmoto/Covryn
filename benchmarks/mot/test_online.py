"""Check the online experiment and the separate post-hoc oracle bounds."""

from hashlib import sha256
import json
from pathlib import Path
import unittest
from tempfile import TemporaryDirectory

import numpy as np

from . import extent, online
from .box_bound import eligible, lower_bounds, sequence, unmatched


class BoundTests(unittest.TestCase):
    def test_unique_slots_and_empty_frames(self):
        self.assertEqual(unmatched(np.zeros((2, 0), dtype=bool)), 2)
        self.assertEqual(unmatched(np.zeros((0, 2), dtype=bool)), 0)
        self.assertEqual(unmatched(np.array([[True], [True]])), 1)
        # A greedy assignment of row 1 to column 1 would miss a valid pair.
        self.assertEqual(unmatched(np.array([[True, True], [True, False]])), 0)

    def test_distractor_is_one_slot_and_bad_order_is_rejected(self):
        with TemporaryDirectory() as directory:
            gt = Path(directory) / "labels.txt"
            path = Path(directory) / "rows.txt"
            gt.write_text("1,4,0,0,20,20,1,6\n")
            path.write_text("1,1,0,0,20,20\n1,2,0,0,20,20\n")
            self.assertEqual(sequence(gt, [path]*3, 2, True)["three_boxes"], 1)
            self.assertEqual(sequence(gt, [path]*3, 2, False)["three_boxes"], 2)
            path.write_text("2,1,0,0,20,20\n1,2,0,0,20,20\n")
            with self.assertRaisesRegex(ValueError, "frame order"):
                sequence(gt, [path]*3, 2, True)

    def test_choose_per_prediction_and_respect_translation_limit(self):
        labels = np.array([[0., 0., 10., 10.], [60., 20., 10., 10.]])
        original = np.array([[4., 0., 10., 10.], [80., 20., 10., 10.]])
        measured = original.copy()
        measured[1] = labels[1]
        self.assertEqual(lower_bounds(original, measured, original, labels), (1, 0))
        original[0, 0] = 5.
        measured[0, 0] = 5.
        self.assertEqual(lower_bounds(original, measured, original, labels), (1, 1))

    def test_smaller_box_inside_larger_box_and_exact_half_overlap(self):
        query = np.array([[1., 0., 5., 10.], [1., 0., 4., 10.]])
        labels = np.array([[0., 0., 10., 10.]])
        np.testing.assert_array_equal(eligible(query, labels, .1), [[True], [False]])


class OnlineTests(unittest.TestCase):
    def test_per_video_regression_cannot_hide_in_sum(self):
        row = dict(TP=100, FN=25, IDSW=7, FP=10, HOTA=60., IDF1=70.)
        old = dict(video=row, COMBINED_SEQ=row)
        new = dict(video=row, COMBINED_SEQ=dict(row, FP=9))
        self.assertEqual(online.failures(new, old), [])
        for change in (dict(TP=99, FN=26), dict(IDSW=8)):
            self.assertTrue(online.failures(dict(new, video=dict(row, **change)), old))
        with self.assertRaises(ValueError):
            online.failures(dict(new, video=dict(row, TP=99)), old)
        for change in (dict(FP=10), dict(HOTA=59.99), dict(IDF1=69.99)):
            updated = dict(new["COMBINED_SEQ"], **change)
            self.assertTrue(online.failures(dict(new, COMBINED_SEQ=updated), old))

    def test_improvement_is_distinct_from_beating_reference(self):
        old = dict(FN=25, IDSW=7, FP=10, HOTA=60., IDF1=70.)
        win = dict(old, FP=9, IDSW=6)
        self.assertEqual(online.comparison_failures(win, old), [])
        for change in (dict(FP=10), dict(IDSW=7), dict(FN=26), dict(IDF1=69.), dict(HOTA=59.)):
            self.assertTrue(online.comparison_failures(dict(win, **change), old))

    def test_archives_preserve_input_and_baseline_hashes(self):
        folder = Path(__file__).parent
        results = folder / "online_results"
        for group, (archive, profile, names, policy) in online.GROUPS.items():
            with self.subTest(group=group):
                data = (results / f"{group}_results.json").read_bytes()
                run = json.loads(data)
                bound = json.loads((results / f"{group}-bound.json").read_bytes())
                self.assertEqual(bound["run_sha256"], sha256(data).hexdigest())
                self.assertEqual(run["source_sha256"], online.file_hash(Path(extent.__file__)))
                self.assertEqual(run["lookahead"], 0)
                self.assertEqual(run["extent"], policy)
                source = (folder / archive).read_bytes()
                self.assertEqual(run["baseline"]["sha256"], sha256(source).hexdigest())
                previous = json.loads(source)
                scores = run["scores"]["online"]
                self.assertEqual(online.failures(scores, previous["scores"][profile]), run["failed_checks"])
                online.reference_scores(group, run["sequences"])
                for name in names:
                    seq = run["sequences"][name]
                    self.assertEqual(seq["output_sha256"][profile],
                                     previous["sequences"][name]["output_sha256"][profile])
                    limits = bound["fp_lower_bounds"][name]
                    self.assertLessEqual(limits["three_boxes"], scores[name]["FP"])
                    self.assertLessEqual(limits["also_translate_original_10pct"], limits["three_boxes"])
