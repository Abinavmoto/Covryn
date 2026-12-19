"""Regression tests for the real, detector-only trace in the recording guide."""

import json
from pathlib import Path
import unittest

from covryn.count import DirectionalCounter


TRACE = Path(__file__).resolve().parents[1] / "examples" / "connectors" / "apple.jsonl"


def events(limit, **settings):
    counter = DirectionalCounter(**settings)
    with TRACE.open(encoding="utf-8") as stream:
        return [(i, event) for i, row in zip(range(limit), stream)
                for event in counter.update(json.loads(row))]


class AppleReplayTests(unittest.TestCase):
    def test_event_needs_both_observations_and_no_later_frame(self):
        self.assertEqual(events(30), [])
        result = events(31)
        self.assertEqual(result, events(60))
        ((index, event),) = result
        self.assertEqual((index, event["track_id"], event["direction"]), (30, 4, "right_to_left"))
        self.assertEqual([(event[k]["frame_id"], event[k]["detection_index"],
                           event[k]["center_px"][0]) for k in ("start", "end")],
                         [(23, 4, 212), (30, 4, 190)])
        self.assertEqual(event["event_id"],
                         "74c9c3c3e54e778fa45cb29569a064ddb6ceec35d74c3a2915022fc91c4c346b")

    def test_shorter_window_rejects_same_crossing(self):
        self.assertEqual(events(60, max_event_gap_s=0.1), [])
