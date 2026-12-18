from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from ..repairs.test_policy import sample
from ..returning.calibrate import FEATURES
from .features import DEV, HELD, specs
from .identity import DIM
from .learned import load_model
from .policy import Comparison, METHODS, PRIMARY, damp
from .replay import write
from .score import verify


def policy():
    calibration = dict(features=FEATURES, intercept=-5., coefficients=[0.] * len(FEATURES))
    return Comparison(640, 480, 10, calibration, load_model("full"))


def frame(t, level=100., ids=(7,)):
    rows, risk, zoom, other = sample(t, ids, score=.90, support=.9)
    zoom[:, 1:] = rows[:, 2:6] + [6., 0., 10., 0.]
    return rows, risk, zoom, other, np.full((len(ids), DIM), level)


class ComparisonTests(unittest.TestCase):
    def test_geometry_masks_and_empty_stream(self):
        live = policy()
        for t in range(1, 8):
            obs = frame(t, ids=(7, 8) if t <= 4 else ())
            before = [a.copy() for a in obs]
            reports = live.update(*obs)
            self.assertEqual(set(reports), set(METHODS))
            for a, b in zip(before, obs, strict=True):
                np.testing.assert_array_equal(a, b)
            for key in ("unchanged_box", "unrestricted", "learned"):
                np.testing.assert_array_equal(reports[key].keep, reports[PRIMARY].keep)
            self.assertEqual(len(reports[PRIMARY].predictions), 0)
            if t == 4:
                self.assertTrue(reports[PRIMARY].keep.all())
                self.assertFalse(np.array_equal(reports[PRIMARY].boxes, obs[0][:, 2:6]))

    def test_return_needs_a_positive_history_vote(self):
        saved = []
        for level, accepted in ((100., True), (180., False), (0., False)):
            live = policy()
            for t in range(1, 5):
                old = live.update(*frame(t))
            saved.append(old)
            for t in (5, 6):
                live.update(*frame(t, ids=()))
            results = live.update(*frame(7, level))
            self.assertTrue(results["combined"].keep[0])
            self.assertEqual(results["verified_return"].keep[0], accepted)
            self.assertFalse(results[PRIMARY].keep[0])
        for key in METHODS:
            for report in saved[1:]:
                for field in ("boxes", "keep", "predictions"):
                    np.testing.assert_array_equal(getattr(report[key], field), getattr(saved[0][key], field))

    def test_overlap_guard_preserves_row_order_and_limits_correction(self):
        boxes = np.array([[0., 0., 30., 50.], [2., 0., 32., 50.], [51., 0., 70., 50.]])
        values = damp(boxes, boxes + 2)
        np.testing.assert_array_equal(values[:2], boxes[:2])
        np.testing.assert_array_equal(values[-1], boxes[-1] + 2)
        np.testing.assert_array_equal(values[::-1], damp(boxes[::-1], boxes[::-1] + 2))

    def test_spatial_origin_and_frame_count(self):
        for group, start in (("sports", "1,7,0.000000,0.000000,"),
                             ("dance_new", "1,7,1.000000,1.000000,")):
            f = StringIO()
            write(f, 1, [(0, 0, 100, 30, 7)], group)
            self.assertTrue(f.getvalue().startswith(start))

    def test_held_frames_are_distinct_from_development(self):
        def fingerprints(groups):
            return {s["jpeg_sha256"] for g in groups for s in specs(g).values()}
        self.assertTrue(fingerprints(DEV).isdisjoint(fingerprints(HELD)))
        self.assertEqual(len(fingerprints(HELD)), 14)
        self.assertEqual(sum(s["frames"] for g in HELD for s in specs(g).values()), 5113)

    def test_tampered_lock_stops_before_annotations(self):
        with TemporaryDirectory() as tmp, patch(__package__ + ".score.HERE", Path(tmp)):
            path = Path(tmp)
            (path / "manifest.json").write_text("not an approved trajectory")
            (path / "lock.json").write_text('{"primary":"adaptive","sports":"wrong"}')
            with self.assertRaisesRegex(ValueError, "Unexpected input"):
                verify("sports", path, path / "missing")
