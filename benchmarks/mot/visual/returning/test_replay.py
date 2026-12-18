"""Check streaming behavior, held-out calibration and KITTI conversions."""

from importlib.util import find_spec
from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from ..repairs.test_policy import sample
from .calibrate import FEATURES
from .policy import Comparison, PRIMARY
from .replay import write
from .score import measure, reentries


def model():
    return Comparison(640, 480, 10, dict(features=FEATURES, intercept=-5.,
                                        coefficients=[0.] * len(FEATURES)))


class ReturnTests(unittest.TestCase):
    def test_return_can_be_immediate_and_is_specific_to_an_id(self):
        state = model()
        for t in range(1, 4):
            state.update(*sample(t, score=.9, support=.8))
        state.update(*sample(4, ()))
        refreshed = state.update(*sample(5, (7, 8), score=.9, support=.8))
        self.assertEqual(state.returning.tolist(), [True, False])
        self.assertEqual(refreshed[PRIMARY].keep.tolist(), [True, False])
        self.assertFalse(refreshed["visual"].keep.any())
        self.assertFalse(refreshed["without_rescue"].keep.any())
        self.assertEqual(len(refreshed[PRIMARY].predictions), 0)

    def test_disagreement_and_expiry_do_not_reopen_a_track(self):
        state = model()
        state.update(*sample(1))
        state.update(*sample(2, ()))
        result = state.update(*sample(3, support=0.))
        self.assertTrue(state.returning[0])
        self.assertFalse(result[PRIMARY].keep[0])
        for t in range(4, 31):
            state.update(*sample(t, ()))
        self.assertEqual(state.last, {})
        state.update(*sample(31, support=.9))
        self.assertFalse(state.returning[0])

    def test_prefix_is_identical_after_a_different_suffix(self):
        a, b = model(), model()
        for t in range(1, 4):
            obs = sample(t, support=.8, shift=float(t))
            before = [x.copy() for x in obs]
            left = a.update(*obs)
            for now, old in zip(obs, before, strict=True):
                np.testing.assert_array_equal(now, old)
            right = b.update(*obs)
        a.update(*sample(4, ()))
        b.update(*sample(4, (8, 9), support=0.))
        for k in left:
            for attr in ("keep", "boxes", "predictions"):
                np.testing.assert_array_equal(getattr(left[k], attr), getattr(right[k], attr))

    def test_skip_and_double_update_rejected(self):
        state = model()
        with self.assertRaises(ValueError):
            state.update(*sample(2))
        state.update(*sample(1))
        with self.assertRaises(ValueError):
            state.update(*sample(1))

    def test_return_accounting_distinguishes_forecasts_and_ignored_boxes(self):
        obs = {(1, 2): 1, (1, 3): 0, (3, 2): -1, (3, 3): 1, (7, 2): 1}
        pred = {(1, 2): 1, (2, 2): 0, (3, 3): 1, (7, 2): 1}
        counts = reentries(obs, pred, 3)
        self.assertEqual(counts["returns"], 2)
        self.assertEqual(counts["accepted_returns"], 1)
        self.assertEqual(counts["forecast_FP"], 1)
        self.assertEqual(counts["original_ignored"], 1)
        self.assertEqual(counts["accepted_TP"], 1)

    def test_writer_preserves_kitti_corners_and_rejects_duplicate_ids(self):
        f = StringIO()
        write(f, 1, [(0, 5, 20, 25, 7)], True)
        fields = f.getvalue().split()
        self.assertEqual(fields[:3], ["0", "7", "Pedestrian"])
        self.assertEqual(list(map(float, fields[6:10])), [0., 5., 20., 25.])
        with self.assertRaises(ValueError):
            write(f, 2, [(1, 3, 4, 10, 7)] * 2, True)


@unittest.skipUnless(find_spec("trackeval"), "requires optional TrackEval")
class KittiTests(unittest.TestCase):
    def test_native_filters_and_compacted_ids(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "gt/label_02").mkdir(parents=True)
            (root / "gt/evaluate_tracking.seqmap.training").write_text("0001 empty 0 2\n")
            gt = root / "gt/label_02/0001.txt"
            gt.write_text("0 50 Pedestrian 0 0 0 12 13 45 90 1 1 1 1 1 1 0\n"
                          "0 12 Person 0 0 0 60 0 96 72 1 1 1 1 1 1 0\n"
                          "1 50 Pedestrian 0 0 0 12 13 45 90 1 1 1 1 1 1 0\n")
            folder = root / "tracker/data"
            folder.mkdir(parents=True)
            with (folder / "0001.txt").open("w") as f:
                write(f, 1, [(60, 0, 96, 72, 9), (12, 13, 45, 90, 123), (108, 0, 120, 15, 8)], True)
                write(f, 2, [(12, 13, 45, 90, 321)], True)
            scores, runs = measure("tracker", root=root, target=root, group="kitti", names=["0001"])
            self.assertEqual(runs["0001"].tracker.tolist(), [123, 321])
            self.assertEqual(runs["0001"].status.tolist(), [-1, 1, -1, 1])
            self.assertEqual(scores["0001"]["IDSW"], 1)
