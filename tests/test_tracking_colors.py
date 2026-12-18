"""Public RGB metadata validation, session replay and retry behavior."""
from itertools import repeat
import unittest

import numpy as np

from covryn import MultiObjectTracker
from examples.connectors.count import demo
from examples.connectors.replay import Session


class ColorMetadataTests(unittest.TestCase):
    def test_invalid_rows_leave_timestamp_and_assignments_unchanged(self):
        boxes = [[0, 0, 10, 10]]
        tracker = MultiObjectTracker()
        tracker.update(0, boxes, appearance_rgb=np.array([[0, 128, 255]], dtype=np.uint8))
        old = tracker.associations()
        for bad in ([], repeat(None), [[-1, 0, 0]], [[0, 256, 0]], [[False, 2, 3]],
                    [[0, 2.5, 4]], [[0, 1]], [[1, 2, 3, 4]], ["rgb"], [np.array(3)]):
            with self.subTest(rgb=bad), self.assertRaisesRegex(ValueError, "appearance_rgb"):
                tracker.update(0.1, boxes, appearance_rgb=bad)
            self.assertEqual(tracker.associations(), old)
        self.assertEqual(tracker.update(0.1, boxes, appearance_rgb=iter([None]))[0].hits, 2)

    def test_invalid_replay_sample_does_not_advance_session(self):
        session = Session()
        record = next(demo())
        row = record["detections"][0]
        row["appearance_rgb"] = [0, 255, None]
        with self.assertRaisesRegex(ValueError, "appearance_rgb"):
            session.update(record)
        row["appearance_rgb"] = [0, 255, 0]
        self.assertEqual(session.update(record), Session().update(record))

    def test_single_stage_ranking_uses_color_for_both_metrics(self):
        for metric in ("mahalanobis", "gaussian_likelihood"):
            tracker = MultiObjectTracker(association_metric=metric)
            boxes = [[0, 0, 10, 10], [2, 0, 12, 10]]
            colors = [(0, 0, 0), (255, 255, 255)]
            tracker.update(0, boxes, appearance_rgb=colors)
            tracker.update(.1, boxes, appearance_rgb=colors[::-1])
            self.assertEqual([a.track_id for a in tracker.associations()], [2, 1])
