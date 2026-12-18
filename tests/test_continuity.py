"""Guard the synthetic controls against label leakage and silent drops."""

import unittest
from unittest.mock import Mock

from covryn import DetectionAssociation
from benchmarks.detection.continuity import evaluate, scenes, video


class ContinuityTests(unittest.TestCase):
    def test_indistinguishable_crossing_and_reversal_send_identical_inputs(self):
        paths = dict(scenes())
        for reverse in (False, True):
            for a, b in ((None, None), ("identical", "identical"), ("moderate", "swapped"),
                         ("distinct", "distinct_swapped")):
                left, right = Mock(wraps=video()), Mock(wraps=video())
                evaluate(left, paths["ambiguous_crossing"], reverse, a)
                evaluate(right, paths["ambiguous_reversal"], reverse, b)
                self.assertEqual(left.update.call_args_list, right.update.call_args_list)

    def test_clear_colors_resolve_crossing_but_can_mislead_on_turns(self):
        paths = dict(scenes())
        for reverse in (False, True):
            for name, mode, switches in (("ambiguous_crossing", "distinct", 0),
                                         ("ambiguous_crossing", "identical", 2),
                                         ("ambiguous_reversal", "distinct_swapped", 2)):
                result = evaluate(video(), paths[name], reverse, mode)
                self.assertEqual(result["id_switches"], switches)
                self.assertEqual(result["assigned"], result["visible"])

    def test_missing_assignment_is_neither_a_switch_nor_a_recovery(self):
        tracker = Mock()
        tracker.update.return_value = []
        link = DetectionAssociation(0, 1, "birth")
        tracker.associations.side_effect = [[link], [], [], [link]]
        result = evaluate(tracker, [(30,), (None,), (36,), (39,)])
        self.assertEqual(result, dict(visible=3, assigned=2, confirmed=0,
                                      id_switches=0, original_id=2, gaps=1, recovered=0,
                                      shared_ids=0))

    def test_recovery_can_assign_one_id_to_two_distinct_parts(self):
        paths = dict(scenes())
        left, right = Mock(wraps=video()), Mock(wraps=video())
        stopped = evaluate(left, paths["hidden_stop"])
        replaced = evaluate(right, paths["hidden_replacement"])
        self.assertEqual(left.update.call_args_list, right.update.call_args_list)
        self.assertEqual(stopped["recovered"], replaced["shared_ids"])

    def test_recovery_handles_a_stop_but_cannot_detect_a_hidden_replacement(self):
        paths = dict(scenes())
        for reverse in (False, True):
            for path in ("hidden_stop", "hidden_turn"):
                before = evaluate(video(), paths[path], reverse)
                after = evaluate(video(recovery=True), paths[path], reverse)
                self.assertEqual((before["recovered"], after["recovered"]), (0, 1))
                self.assertEqual(after["assigned"], after["visible"])
            for enabled in (False, True):
                other = evaluate(video(recovery=enabled), paths["hidden_replacement"], reverse)
                self.assertEqual(other["shared_ids"], int(enabled))
                through = evaluate(video(recovery=enabled), paths["both_hidden"], reverse)
                self.assertEqual(through["recovered"], 2)

    def test_hidden_targets_are_scored_on_first_return(self):
        paths = dict(scenes())
        for name, gaps in (("one_hidden", 1), ("both_hidden", 2)):
            for reverse in (False, True):
                result = evaluate(video(), paths[name], reverse)
                self.assertEqual(result["gaps"], gaps)
                self.assertEqual(result["assigned"], result["visible"])
                self.assertLessEqual(result["recovered"], gaps)
