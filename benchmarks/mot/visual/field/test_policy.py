"""Test causal updates, linked detections and the cold replay safeguard."""

import unittest

import numpy as np

from .policy import Combined, Decisions, PRIMARY, adjusted_width
from .recovery import Recovery
from .replay import emit, validate_prefix


def frame(t, keys=(1,), box=(0, 0, 20, 80)):
    return np.array([(t, k, *box, 1, .8, *box, t) for k in keys], dtype=float).reshape(-1, 13)


def det(t, count=1, box=(0, 0, 20, 80)):
    return np.array([(t, *box, .45)] * count, dtype=float).reshape(-1, 6)


def warm(length=3, ids=(1,)):
    method = Recovery()
    for t in range(1, length + 1):
        method.update(frame(t, ids), det(t))
    return method


class FieldTests(unittest.TestCase):
    def test_recover_only_first_absent_frame_using_a_real_detection(self):
        blank = frame(4, ())
        detected = det(4, box=(3, 0, 23, 80))
        blank.flags.writeable = detected.flags.writeable = False
        method = warm()
        extra = method.update(blank, detected)
        np.testing.assert_array_equal(extra, [[4, 1, 1.5, 0, 21.5, 80, 1, .45, 3, 0, 23, 80, 4]])
        self.assertFalse(len(method.update(frame(5, ()), det(5))))
        self.assertFalse(len(warm(2).update(blank, detected)))
        self.assertFalse(len(warm().update(blank, det(4, 0))))

    def test_no_borrowed_ambiguous_or_oversized_detection(self):
        blank = frame(4, ())
        self.assertFalse(len(warm(3, (1, 2)).update(blank, det(4))))
        self.assertFalse(len(warm().update(blank, det(4, 2))))
        self.assertFalse(len(warm().update(frame(4, (2,)), det(4))))
        self.assertFalse(len(warm().update(blank, det(4, box=(0, 0, 25, 80)))))

    def test_standalone_matches_primary_and_empty_resets_streak(self):
        primary, all_runs = Combined(), Decisions()
        for t in range(1, 8):
            rows = frame(t, () if t == 5 else (1,))
            rows.flags.writeable = False
            reports = all_runs.update(rows, det(t))
            np.testing.assert_array_equal(primary.update(rows, det(t)), reports[PRIMARY])
            self.assertEqual(len(reports["streak"]), int(t in (3, 4)))
        with self.assertRaises(ValueError):
            all_runs.update(frame(8, (2, 2)), det(8))

    def test_width_control_never_moves_centres(self):
        b = np.array([[0., 0., 20., 80.], [20., 20., 70., 80.]])
        updated = adjusted_width(b)
        np.testing.assert_allclose(updated[:, :2] + updated[:, 2:], b[:, :2] + b[:, 2:])
        np.testing.assert_array_equal(updated[1], b[1])

    def test_cold_prefix_detects_modified_observation_or_output(self):
        short = dict(rows=frame(1), det=det(1), ocsort=np.empty((0, 6)))
        full = dict(short, rows=np.vstack((frame(1), frame(121))))
        outputs = emit(full, 121)
        validate_prefix(short, full, outputs)
        with self.assertRaisesRegex(ValueError, "prefix evidence"):
            validate_prefix(dict(short, rows=frame(1, (2,))), full, outputs)
        with self.assertRaisesRegex(ValueError, "Prefix mismatch"):
            validate_prefix(short, full, dict(outputs, combined=b""))
