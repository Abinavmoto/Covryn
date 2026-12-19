"""Small reproducibility and identity checks without source footage."""

import json
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from .replay import HERE, METHODS, PRIMARY, run
from .score import POOLED, compare, matches, regressions


class IndustrialTests(TestCase):
    def test_maximum_coverage_is_one_to_one(self):
        gt = np.array([[0., 0., 10., 10.], [5., 0., 15., 10.]])
        shared = np.array([[2., 0., 12., 10.]])
        self.assertEqual(matches(gt, shared), 1)
        self.assertEqual(matches(gt, np.vstack([shared, [0., 0., 5., 10.]])), 2)
        self.assertEqual(matches(gt, np.empty((0, 4))), 0)

    def test_renumbering_is_harmless_but_splits_and_merges_are_detected(self):
        def trace(ids):
            return SimpleNamespace(keys=np.array([[1, 1], [2, 1], [3, 2], [4, 2]]),
                                   tracker=np.array(ids), fragments=np.zeros(4, bool),
                                   switches=np.zeros(4, bool))
        before = trace([0, 0, 1, 1])
        same = compare(before, trace([7, 7, 2, 2]))
        self.assertEqual((same["split_ids"], same["merged_ids"]), (0, 0))
        mixed = compare(before, trace([7, 5, 5, -1]))
        self.assertEqual((mixed["split_ids"], mixed["merged_ids"], mixed["lost"]), (1, 1, 1))

    def test_missing_frame_and_prefix_invariance(self):
        rows = np.array([[t, 10., 10., 40., 60., score]
                         for t, score in [(1, .9), (2, .9), (3, .9), (5, .4), (6, .9)]])
        original = rows.copy()
        for method in METHODS[2:]:
            full, _ = run(method, rows, 200, 100, 20, 6)
            early, _ = run(method, rows[:4], 200, 100, 20, 5)
            self.assertTrue(early)
            self.assertEqual(early, b"".join(r for r in full.splitlines(True) if not r.startswith(b"6,")))
            self.assertNotIn(b"\n4,", full)
            np.testing.assert_array_equal(rows, original)

    def test_report_includes_failures_and_excludes_diagnostic_from_primary(self):
        report = json.loads((HERE / "results.json").read_bytes())
        frozen = json.loads((HERE / "frozen.json").read_bytes())
        failures = regressions(report["primary"], report["paired"], frozen, "combined")
        self.assertTrue(failures)
        self.assertEqual(failures, report["combined_failures"])
        for key in METHODS:
            data = report["primary"][key]
            self.assertEqual(set(data), set((*PRIMARY, POOLED)))
            for name in PRIMARY:
                self.assertEqual(data[name]["TP"] + data[name]["FP"],
                                 frozen[name]["methods"][key]["reported"])
                self.assertEqual(data[name]["TP"] + data[name]["FN"], report["coverage"][name]["labels"])
            for field in ("TP", "FP", "FN", "IDSW", "Frag"):
                self.assertEqual(data[POOLED][field], sum(data[n][field] for n in PRIMARY))
