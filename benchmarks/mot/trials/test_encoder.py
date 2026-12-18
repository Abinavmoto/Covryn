"""Invariants for the synthetic belt-coordinate intervention."""

import unittest

import numpy as np

from .encoder import BeltFrame, MODES, gaps, samples, scene


class BeltTests(unittest.TestCase):
    def test_current_sample_moves_coordinates_then_restores_boxes(self):
        seen = []

        def echo(rows):
            seen.append(rows.copy())
            rows[:, 4] = 7
            return rows

        policy = BeltFrame(echo, 2.)
        rows = np.array([[10., 5., 20., 12., .88]])
        rows.flags.writeable = False
        packets = ((0, 400.), (1, 404.), None, (1, 900.), (4, 410.))
        for sample in packets:
            np.testing.assert_array_equal(policy(rows, sample), [[10., 5., 20., 12., 7.]])
        self.assertEqual([a[0, 0] - seen[0][0, 0] for a in seen], [0., -8., -8., -8., -20.])
        self.assertEqual(policy.held, 2)
        self.assertEqual(rows[0, 4], .88)
        self.assertEqual(policy(np.empty((0, 5)), None).shape, (0, 5))

    def test_late_first_packet_establishes_reference_without_a_jump(self):
        seen = []

        def echo(rows):
            seen.append(rows[0, 0])
            return rows

        policy = BeltFrame(echo, 2.)
        rows = np.array([[10., 5., 20., 12., .88]])
        for packet in (None, (0, 1.), (2, 500.), (3, 501.)):
            policy(rows, packet)
        self.assertEqual(seen[:3], [seen[0]] * 3)
        self.assertEqual(seen[3], seen[0] - 2.)
        self.assertEqual(policy.held, 2)

    def test_rejects_future_and_invalid_readings(self):
        policy = BeltFrame(lambda rows: rows, 2.)
        for sample in [(1, 5.), (0, np.nan), (0, np.inf)]:
            with self.assertRaises(ValueError):
                policy(np.empty((0, 5)), sample)
        with self.assertRaises(ValueError):
            BeltFrame(lambda rows: rows, 0.)

    def test_paired_slip_does_not_change_encoder_or_allow_future_samples(self):
        _, travel = scene(3, 300, False)
        _, slipped = scene(3, 300, True)
        np.testing.assert_array_equal(slipped, travel)
        self.assertTrue(np.any(np.diff(travel) == 0))
        self.assertTrue(np.any(np.diff(travel) > 0))
        for mode in MODES:
            if mode == "camera":
                continue
            with self.subTest(mode=mode):
                packets = list(samples(3, mode, 300, travel))
                self.assertEqual(list(samples(3, mode, 300, travel[:73])), packets[:73])
                self.assertTrue(all(p is None or p[0] <= i for i, p in enumerate(packets)))

    def test_regeneration_and_immutable_detection_stream(self):
        a, _ = scene(19, 120, False)
        b, _ = scene(19, 120, False)
        for (labels, keep, rows), (_, _, repeated) in zip(a, b, strict=True):
            self.assertTrue(keep <= labels.keys())
            self.assertFalse(rows.flags.writeable)
            np.testing.assert_array_equal(rows, repeated)

    def test_grace_counts_first_report_even_if_a_later_id_agrees(self):
        box = (1., 2., 11., 12.)
        frames = [({1: box}, {1} if i not in (1, 2) else set(), None) for i in range(6)]
        reports = [[(*box, 7)], [], [], [], [(*box, 9)], [(*box, 7)]]
        self.assertEqual(gaps(frames, reports)["missed"], 1)
        self.assertEqual(gaps(frames, reports, grace=2)["changed"], 1)

    def test_gap_denominator_includes_unreported_endpoints(self):
        box = (1., 2., 11., 12.)
        frames = [({1: box}, {1} if i in (0, 3) else set(), None) for i in range(4)]
        for end, field in [([(*box, 7)], "same"), ([(*box, 9)], "changed"), ([], "missed")]:
            counts = gaps(frames, [[(*box, 7)], [], [], end])
            self.assertEqual(counts[field], 1)
            self.assertEqual(sum(counts.values()), 1)
