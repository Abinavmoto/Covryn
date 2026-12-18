"""Tests for the shared-motion replay adapter and pooled targets."""

import unittest
from unittest.mock import patch

import numpy as np

from . import shared_motion


class SharedMotionTests(unittest.TestCase):
    def test_pooled_targets_allow_equal_recall_but_require_fewer_switches(self):
        old = {"video": {"FN": 100}, "ocsort": {"IDSW": 20}}
        scores = {"scene": {"IDSW": 19, "FN": 99}, "COMBINED_SEQ": {"IDSW": 19, "FN": 100}}
        scenes = {"scene": {"video": {"FN": 99}}}
        shared_motion.check_target(scores, old, scenes)
        with self.assertRaisesRegex(ValueError, "fewer total"):
            shared_motion.check_target(dict(scores, COMBINED_SEQ={"IDSW": 20, "FN": 99}), old, scenes)
        with self.assertRaisesRegex(ValueError, "Pooled recall"):
            shared_motion.check_target(dict(scores, COMBINED_SEQ={"IDSW": 19, "FN": 101}), old, scenes)
        with self.assertRaisesRegex(ValueError, "baseline on scene"):
            shared_motion.check_target(dict(scores, scene={"FN": 100}), old, scenes)

    def test_replay_keeps_fractional_scores_and_source_pixels(self):
        with patch.object(shared_motion.MultiObjectTracker, "for_video") as create:
            create.return_value.update.return_value = []
            update = shared_motion.factory("shared_motion", 30, 1920, 1080)
            create.assert_called_once_with(width=1920, height=1080, fps=30, shared_motion=True)
            rows = np.array([[840., 30., 905., 175., 0.15], [80., 50., 130., 170., 0.85]])
            update(np.empty((0, 5)))
            update(rows)
            create.return_value.update.assert_called_with(
                1 / 30, rows[:, :4].tolist(), scores=[0.15, 0.85], class_ids=[1, 1],
            )
