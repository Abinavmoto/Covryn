"""Synthetic movement, competition, exposure limits and causality checks."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from .flow import Flow, independent
from .policy import Braking, Decisions, Guard, Movement, PRIMARY
from .replay import PREFIX, check_prefix, emit
from .score import verify


def row(k, x, w, score=.8, age=40, y=0, delta=0):
    return [1, k, x, y, x+w, y+100, 1, score, x+delta, y, x+w+delta, y+100, age]


def group(t=0, shift=0, confidence=.4):
    # A central strip moves along with two flanking boxes.
    return np.array([row(7, t+40+shift, 20, confidence, 10),
                     row(9, t, 50), row(5, t+50, 50)], dtype=float)


def pixels(n=3):
    return np.zeros((n, 6, 5, 3), dtype=np.float32)


class PolicyTests(unittest.TestCase):
    def test_moving_independently_or_a_missing_neighbour_prevents_veto(self):
        motion = Movement()
        for t in range(7):
            self.assertTrue(motion.update(group(t)).all())
        np.testing.assert_array_equal(motion.update(group(7)[::-1]), [True, True, False])
        self.assertTrue(motion.update(group(8, shift=4)).all())
        motion.update(group(9)[:2])
        self.assertTrue(motion.update(group(10)).all())
        self.assertEqual(len(motion.update(group()[:0])), 0)

    def test_protection_requires_separate_confident_reports(self):
        guard = Guard()
        for _ in range(30):
            self.assertFalse(guard.update(group(confidence=.9))[0])
        for _ in range(20):
            self.assertFalse(guard.update(group(confidence=.9)[:1])[0])
        self.assertTrue(guard.update(group())[0])
        decisions = Decisions()
        for _ in range(20):
            decisions.update(group(confidence=.8)[:1], pixels(1))
        for _ in range(8):
            out = decisions.update(group(), pixels())
        self.assertFalse(out["unprotected"][0][0])
        self.assertTrue(out[PRIMARY][0][0])

    def test_correction_requires_forward_motion_and_a_previous_observation(self):
        correction = Braking()
        correction.update(np.array([row(2, 0, 50)]))
        now = np.array([row(2, 15, 50, delta=-8)])
        expected = [[7, 0, 65, 100]]
        np.testing.assert_array_equal(correction.update(now), expected)
        np.testing.assert_array_equal(correction.update(now), now[:, 2:6])
        correction.update(group()[:0])
        np.testing.assert_array_equal(correction.update(now), now[:, 2:6])

    def test_pixel_evidence_must_explain_both_halves(self):
        grid = pixels()
        grid[..., 2] = 1
        grid[1, ..., 0], grid[2, ..., 0] = -2, 2
        grid[0, :, :2, 0], grid[0, :, 3:, 0] = -2, 2
        np.testing.assert_array_equal(independent(group(), grid), [False, True, True])
        grid[0, :, 3:, 0] = 3
        self.assertTrue(independent(group(), grid).all())
        self.assertTrue(independent(group(), pixels()).all())
        # First frames have no motion evidence.
        self.assertFalse(Flow().update(np.zeros((60, 60), np.uint8), group()).any())

    def test_invalid_reports_cannot_advance_policy(self):
        live = Decisions()
        for bad in [group()[[0, 0, 1]], group() * np.nan]:
            with self.assertRaises(ValueError):
                live.update(bad, pixels())
        self.assertFalse(live.movement.recent)

    def test_prefix_and_manifest_must_match(self):
        rows = np.vstack([group(i) for i in range(PREFIX+1)])
        rows[:, 0] = np.repeat(np.arange(1, PREFIX+2), 3)
        full = dict(rows=rows, det=rows[:, [0, 8, 9, 10, 11, 7]], flow=pixels(len(rows)),
                    ocsort=rows[:, [0, 8, 9, 10, 11, 1]])
        short = {k: v[:-3] for k, v in full.items()}
        outputs = emit(full, PREFIX+1)
        check_prefix(short, full, outputs)
        with self.assertRaisesRegex(ValueError, "evidence"):
            check_prefix(dict(short, flow=short["flow"]+1), full, outputs)
        with self.assertRaisesRegex(ValueError, PRIMARY):
            check_prefix(short, full, {**outputs, PRIMARY: b""})
        with TemporaryDirectory() as work:
            folder = Path(work)
            (folder / "manifest.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "Unexpected input"):
                verify("holdout", folder, folder / "no-labels", folder)
