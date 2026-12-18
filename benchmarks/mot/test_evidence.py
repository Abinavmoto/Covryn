"""Regression checks for the observation-only and prediction experiments."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from . import evidence, support


class DecisionTests(unittest.TestCase):
    original = dict(TP=100, FN=30, FP=5, IDSW=2, Frag=3, IDF1=50., HOTA=55.)

    def test_pooled_improvement_cannot_hide_a_regression(self):
        before = self.original
        old = dict(video=before, COMBINED_SEQ=before)
        new = dict(video=before, COMBINED_SEQ=dict(before, FP=4))
        self.assertEqual(evidence.local_failures(old, old), ["Pooled FP did not decrease"])
        self.assertEqual(evidence.local_failures(new, old), [])
        for change in (dict(TP=99, FN=31), dict(IDSW=3), dict(Frag=4), dict(IDF1=49.99)):
            self.assertTrue(evidence.local_failures(dict(new, video=dict(before, **change)), old))
        with self.assertRaises(ValueError):
            evidence.local_failures(dict(new, video=dict(before, TP=98)), old)
        for key in ("HOTA", "IDF1"):
            worse = dict(new["COMBINED_SEQ"], **{key: before[key] - 0.1})
            self.assertTrue(evidence.local_failures(dict(new, COMBINED_SEQ=worse), old))

    def test_require_strict_win_on_fp_and_switches(self):
        refs = {"other": self.original}
        win = dict(self.original, FP=4, IDSW=1)
        self.assertEqual(evidence.reference_failures(win, refs), [])
        for change in (dict(FP=5), dict(IDSW=2), dict(FN=31), dict(IDF1=49.9), dict(HOTA=54.9)):
            self.assertTrue(evidence.reference_failures(dict(win, **change), refs))


class ReplayTests(unittest.TestCase):
    def test_decision_log_and_trajectories_are_independent_of_labels(self):
        with TemporaryDirectory() as tmp:
            source = Path(tmp) / "video"
            (source / "det").mkdir(parents=True)
            (source / "gt").mkdir()
            (source / "seqinfo.ini").write_text(
                "[Sequence]\nname=video\nseqLength=8\nframeRate=30\nimWidth=640\nimHeight=480\n"
            )
            # Frame five lacks a detection after three confirmed observations.
            (source / "det/det.txt").write_text("".join(
                f"{i},-1,150,150,90,180,0.96\n" for i in range(1, 9) if i != 5
            ))
            labels = source / "gt/gt.txt"
            labels.write_text("1,1,150,150,90,180,1,1,1\n")
            out = Path(tmp) / "first"
            first = evidence.replay(source, out, "frcnn")
            labels.write_text("changed labels")
            second = evidence.replay(source, Path(tmp) / "second", "frcnn")
            self.assertNotEqual(first.pop("labels_sha256"), second.pop("labels_sha256"))
            self.assertEqual(first, second)
            changes = [json.loads(s) for s in (out / "decisions/video.jsonl").read_text().splitlines()]
            self.assertEqual([f for f, _, reason in changes if reason == "predicted"], [5])
            for method in evidence.METHODS:
                rows = (out / method / "data/video.txt").read_text().splitlines()
                self.assertEqual(any(line.startswith("5,") for line in rows), method in ("coverage", "bridged"))


class Reports(unittest.TestCase):
    def test_archives_match_frozen_policy_and_comparisons(self):
        for group in evidence.GROUPS:
            with self.subTest(group=group):
                folder = Path(__file__).with_name("evidence_results")
                data = json.loads((folder / f"{group}.json").read_bytes())
                self.assertEqual(data["policy_sha256"], evidence.file_hash(Path(support.__file__)))
                self.assertEqual(data["lookahead"], 0)
                expected = evidence.report(group, data["sequences"], data["scores"])
                for field in ("references", "failures", "score_input", "for_video"):
                    self.assertEqual(data[field], expected[field])
                for name, seq in data["sequences"].items():
                    c = seq["counts"]
                    self.assertEqual(set(seq["output_sha256"]), set(data["scores"]))
                    original, gate, observed, coverage, bridged = (data["scores"][k][name] for k in evidence.METHODS)
                    dropped = c.get("weak_and_displaced", 0) + c.get("edge_sliver", 0)
                    emitted = c["original"] - dropped
                    for row, count in ((original, c["original"]), (gate, emitted), (observed, emitted),
                                       (coverage, emitted + c.get("predicted", 0)),
                                       (bridged, emitted + c.get("predicted", 0))):
                        # Some emitted rows are ignored by distractor handling.
                        self.assertLessEqual(row["TP"] + row["FP"], count)
                        self.assertEqual(row["TP"] + row["FN"], original["TP"] + original["FN"])
