"""Check the OC-SORT experiment harness without downloading tracker code."""

from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from .control import controls


SPEC = dict(width=100, height=60, frames=4, fps=20)


class ControlTests(unittest.TestCase):
    def test_isolated_ordered_replay_including_empty_frames(self):
        rows = np.array([[2., 8, 4, 30, 58, .7], [2., 12, 0, 23, 6, .2], [4., 1, 2, 3, 4, .5]])
        rows.flags.writeable = False
        calls = []

        def factory(**options):
            batches = []
            calls.append((options, batches))

            def update(current, image, model):
                self.assertEqual(image, (60, 100))
                self.assertEqual(image, model)
                batches.append(current.copy())
                current[:, 4] = 1
                return current

            return SimpleNamespace(update=update)

        with patch(__package__ + ".control._load", return_value=SimpleNamespace(OCSort=factory)) as load:
            outputs = controls(rows, SPEC)
        expected = {"ocsort": (.50, 3, False), "ocsort_byte": (.50, 3, True),
                    "ocsort_one": (.50, 1, False), "ocsort_20": (.20, 3, False),
                    "ocsort_30": (.30, 3, False)}
        self.assertEqual(load.call_count, len(expected))
        self.assertEqual(outputs.keys(), expected.keys())
        for key, (opts, batches) in zip(outputs, calls, strict=True):
            self.assertEqual((opts["det_thresh"], opts["min_hits"], opts["use_byte"]), expected[key])
            self.assertEqual(list(map(len, batches)), [0, 2, 0, 1])
            np.testing.assert_array_equal(np.concatenate(batches), rows[:, 1:])
            np.testing.assert_array_equal(outputs[key][:, :5], rows[:, :5])

    def test_bad_frames_rejected_before_loading(self):
        for stamps in ([0], [2, 1], [1.5], [np.nan], [5]):
            det = np.ones((len(stamps), 6))
            det[:, 0] = stamps
            with self.subTest(stamps=stamps), self.assertRaises(ValueError):
                controls(det, SPEC)
