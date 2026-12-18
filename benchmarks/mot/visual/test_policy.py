"""Causal controls and proposed-box geometry without any model downloads."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from ..run import file_hash
from .compare import read_features
from .confirm import Confirmation
from .policy import METHODS, Policies
from .transfer import cutoff
from .zoom import Zoom


def rows(t, n=1):
    data = np.zeros((n, 13))
    data[:, 0] = t
    data[:, 1] = np.arange(1, n+1)
    data[:, 2:6] = data[:, 8:12] = [16, 32, 48, 96]
    data.flags.writeable = False
    return data


def update(policy, t, n=1, *, missing=False):
    value = np.nan if missing else 0.
    return policy.update(rows(t, n), np.full(n, .75), np.full((n, 5), value),
                         np.column_stack([np.full((n, 2), np.nan), np.full((n, 2), value)]))


class PolicyTests(unittest.TestCase):
    def test_abstention_keeps_every_observation(self):
        state = Policies()
        for t in range(1, 6):
            result = update(state, t, missing=True)
            self.assertEqual(set(result), set(METHODS))
            for keep, boxes in result.values():
                self.assertTrue(keep.all())
                np.testing.assert_array_equal(boxes, rows(t)[:, 2:6])

    def test_probation_after_gap_and_negative_streak(self):
        state = Policies()
        for t in range(1, 4):
            self.assertTrue(update(state, t)["probation"][0][0])
        update(state, 4, 0)
        new = update(state, 5)
        self.assertFalse(new["probation"][0][0])
        self.assertTrue(new["guarded"][0][0])
        repeated = update(state, 6)
        self.assertFalse(repeated["guarded"][0][0])
        self.assertTrue(update(state, 7)["probation"][0][0])
        with self.assertRaises(ValueError):
            update(state, 7)

    def test_refinement_requires_two_independent_supports(self):
        zoom = np.array([[.8, 20, 32, 52, 96]] * 2)
        other = np.full((2, 4), np.nan)
        other[1, 3] = .2
        decision = Policies().update(rows(1, 2), np.ones(2), zoom, other)
        np.testing.assert_array_equal(decision["refine"][1], [[16, 32, 48, 96], [17, 32, 49, 96]])
        self.assertTrue(decision["guarded"][0].all())

    def test_zoom_inverts_crop_and_rejects_cross_tile_and_nonperson(self):
        with patch("benchmarks.mot.visual.zoom.YoloXNano") as model:
            zoom = Zoom(None)
            model.return_value.detect.return_value = [
                dict(class_id=0, bbox=[20, 40, 84, 168], confidence=.6),
                dict(class_id=0, bbox=[20, 40, 110, 168], confidence=.9),
                dict(class_id=1, bbox=[20, 40, 84, 168], confidence=.95)]
            image = np.zeros((128, 64, 3), np.uint8)
            z = zoom.update(image, rows(1, 9))
            np.testing.assert_allclose(z[[0, 8]], [[.6, 16, 32, 48, 96]] * 2)
            self.assertTrue(np.all(z[1:8, 0] == 0))
            self.assertTrue(np.isnan(z[1:8, 1:]).all())
            self.assertEqual(model.return_value.detect.call_count, 2)

    def test_majority_entry_and_grace_are_different(self):
        state = Confirmation()

        def decide(hog, nano, zoom, stable, ids=(7,)):
            decisions = {k: (np.full(len(ids), v, dtype=bool), None)
                         for k, v in zip(("hog", "nanodet", "zoom", "streak"),
                                         (hog, nano, zoom, stable), strict=True)}
            return state.update(np.asarray(ids), decisions)

        # A single NanoDet veto matters for entry, yet the majority passes.
        first = decide(True, False, True, False)
        self.assertTrue(first["majority"][0])
        self.assertFalse(first["entry"][0])
        # Only the first consecutive veto receives grace.
        self.assertTrue(decide(False, False, True, True)["grace"][0])
        self.assertFalse(decide(False, False, True, True)["grace"][0])
        self.assertTrue(decide(True, True, True, True)["entry"][0])
        decide(False, False, False, False, ids=())
        self.assertFalse(decide(False, False, False, True)["grace"][0])

    def test_calibration_cutoff_keeps_ties_with_a_hit(self):
        with patch("benchmarks.mot.visual.transfer.predict", return_value=np.array([.3, .6, .6, .7])):
            result = cutoff({"fill": [0.]}, np.zeros((4, 1)), np.array([0, 0, 1, 1]))
        self.assertEqual(result, dict(limit=.6, above=1))

    def test_reject_mixed_frame_sources(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            for part, cols in (("zoom", 5), ("other", 4)):
                path = root / f"video.{part}.npy"
                np.save(path, np.ones((5, cols)))
                meta = dict(name="video", frames=1, fps=25, queries=1, rows=5,
                            jpeg_sha256=part, features_sha256=file_hash(path))
                path.with_suffix(".json").write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "Inconsistent"):
                read_features(root, "video", 1, 25, 5)
