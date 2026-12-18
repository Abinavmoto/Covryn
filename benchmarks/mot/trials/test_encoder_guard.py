"""Checks for the separate synthetic observer experiment."""

import unittest

from .encoder_guard import observe


class ObserverTests(unittest.TestCase):
    def test_gap_prediction_and_bounded_reentry(self):
        samples = [(0, 10.), (1, 22.), None, (2, 55.), (4, 1000.)]
        outputs = list(observe(samples))
        self.assertEqual(outputs, [(0, 10.), (1, 16.), (2, 19.), (3, 22.), (4, 31.)])
        self.assertEqual(list(observe(samples[:4])), outputs[:4])

    def test_earliest_packet_and_outage_limit(self):
        self.assertEqual(list(observe([None, (0, 22.)])), [None, None])
        outputs = list(observe([(0, 10.), (1, 22.)] + [None] * 20))
        self.assertEqual(outputs[13][1], 52.)
        self.assertEqual(outputs[13][1], outputs[-1][1])

    def test_reject_invalid_observations(self):
        with self.assertRaisesRegex(ValueError, "finite"):
            list(observe([(0, 0.), (1, float("nan"))]))
        with self.assertRaisesRegex(ValueError, "frame rate"):
            list(observe([], fps=0))

    def test_speed_limit_and_future_packets(self):
        samples = [(i, 500. * i) for i in range(10)] + [None]
        outputs = list(observe(samples))
        self.assertEqual(outputs[-1][1] - outputs[-2][1], 16.)
        with self.assertRaisesRegex(ValueError, "future"):
            list(observe([(1, 12.)]))
