"""A cold start must preserve the inputs and the reports actually shown."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from . import replay, score
from .control import CONTROLS
from .test_policy import row


class ProtocolTests(unittest.TestCase):
    def test_cold_replay_compares_detector_and_all_outputs(self):
        n = replay.PREFIX + 1
        rows = np.asarray([row() for _ in range(n)], float)
        rows[:, 0] = np.arange(1, n + 1)
        full = {"det": rows[:, [0, 8, 9, 10, 11, 7]], "rows": rows,
                "ocsort": rows[:, [0, 8, 9, 10, 11, 1]]}
        early = {k: a[:-1] for k, a in full.items()}

        def stub(det, spec):
            return {k: full["ocsort"][:len(det)] for k in CONTROLS}

        with patch.object(replay, "controls", side_effect=stub):
            outputs = replay.emit(full, dict(frames=n))
            replay.check_prefix(early, full, {}, outputs)
            changed = dict(early, det=early["det"] + .01)
            with self.assertRaisesRegex(ValueError, "evidence"):
                replay.check_prefix(changed, full, {}, outputs)
            for key in outputs:
                with self.subTest(key=key), self.assertRaisesRegex(ValueError, key):
                    replay.check_prefix(early, full, {}, {**outputs, key: b""})

    def test_tamper_rejected_before_accessing_labels(self):
        with TemporaryDirectory() as directory:
            target = Path(directory)
            (target / "manifest.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Unexpected input"):
                score.verify("holdout", target, target / "absent", target)

    def test_maximum_overlap_counts_unmatched_boxes_only(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "reports.txt"
            path.write_text("1,1,0,0,4,10\n1,2,0,0,10,10\n2,3,5,10,50,20\n")
            gt = np.array([[1., 1., 0., 0., 10., 10.]])
            self.assertEqual(score.proximity(path, np.array([0, 1, 0]), gt, 2),
                             {"under_10": 1, "10_to_40": 0, "40_to_50": 1, "at_least_50": 0})
