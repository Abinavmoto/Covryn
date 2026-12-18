"""Current-frame localization checks using synthetic source-pixel boxes."""

from copy import deepcopy
from types import SimpleNamespace
import unittest

from .extent import estimate


def track(key, box, *, cls=1, confirmed=True, observed=True, score=0.95):
    return SimpleNamespace(id=key, bbox=box, class_id=cls, confidence=score,
                           confirmed=confirmed, observed=observed)


def link(key, index):
    return SimpleNamespace(track_id=key, detection_index=index)


def frame(tracks, raw=None, *, extent="full", scored=False, size=100):
    links = [link(t.id, i) for i, t in enumerate(tracks)]
    return estimate(tracks, links, raw if raw is not None else [t.bbox for t in tracks],
                    width=size, height=size, extent=extent, scored=scored)


class ExtentTests(unittest.TestCase):
    def test_exact_row_links_preserve_ids_inputs_and_observation_status(self):
        tracks = [track(42, [10, 10, 30, 30]), track(7, [60, 20, 80, 40]),
                  track(8, [10, 10, 30, 30], confirmed=False),
                  track(9, [10, 10, 30, 30], observed=False)]
        # Only the linked rows of this frame may be read. An attempted scan
        # or positional lookup hits a missing key, including for tentative IDs.
        links = [link(7, 2), link(8, 0), link(42, 3)]
        rows = {2: [56, 20, 76, 40, 0.95], 3: [14, 18, 34, 38, 0.95]}
        snapshot = deepcopy((tracks, links, rows))
        result = estimate(tracks, links, rows, width=100, height=100, extent="full", scored=True)
        self.assertEqual(result, {42: (11, 12, 31, 32), 7: (59, 20, 79, 40)})
        self.assertEqual((tracks, links, rows), snapshot)

    def test_all_edges_preserve_the_interior_side_at_both_scales(self):
        for filtered, measured, full in (
            ((1, 40, 11, 60), (0, 40, 11, 60), (-4, 40, 11, 60)),
            ((40, 1, 60, 11), (40, 0, 60, 11), (40, -4, 60, 11)),
            ((89, 40, 99, 60), (89, 40, 100, 60), (89, 40, 104, 60)),
            ((40, 89, 60, 99), (40, 89, 60, 100), (40, 89, 60, 104)),
        ):
            for scale in (1, 3):
                def pixels(box):
                    return tuple(x * scale for x in box)

                peers = [pixels((x, 20, x + 10, 30)) for x in (20, 40, 60)]
                tracks = [track(99, pixels(filtered)), *(track(i, b) for i, b in enumerate(peers))]
                for mode, expected in (("visible", measured), ("full", full)):
                    with self.subTest(filtered=filtered, scale=scale, mode=mode):
                        boxes = frame(tracks, [pixels(measured), *peers], extent=mode, size=100 * scale)
                        self.assertEqual(boxes[99], pixels(expected))

    def test_peers_are_current_interior_observations_of_the_same_class(self):
        edge = track(10, (0, 40, 10, 60))
        squares = [track(i, (x, 20, x + 10, 30)) for i, x in enumerate((20, 40, 60))]
        limited = [edge, *squares[:2], track(4, squares[2].bbox, cls=2),
                   track(5, squares[2].bbox, observed=False),
                   track(6, squares[2].bbox, confirmed=False), track(7, (0, 60, 10, 70))]
        before = frame(limited)
        self.assertEqual(before[10], edge.bbox)
        self.assertEqual(frame([edge, *squares])[10], (-5, 40, 10, 60))
        self.assertEqual(frame(limited), before)
        self.assertEqual(before[10], edge.bbox)

    def test_neighbor_in_either_representation_blocks_isolated_corrections(self):
        far, near = (60, 60, 80, 80), (15, 10, 25, 30)
        for filtered, measured in (((1, 10, 21, 30), (0, 10, 21, 30)),
                                   ((10, 10, 30, 30), (14, 10, 34, 30))):
            for other, raw in ((near, far), (far, near)):
                boxes = frame([track(1, filtered), track(2, other)], [measured, raw],
                              extent="visible", scored=True)
                self.assertEqual(boxes[1], filtered)

    def test_skip_unreliable_measurements_and_reject_invalid_inputs(self):
        box = (10, 10, 30, 30)
        shifted = (14, 10, 34, 30)
        for scored, score, raw in ((False, 1, shifted), (True, 0.89, shifted),
                                   (True, 1, (10, 10, 40, 30)), (True, 1, (-1, 10, 19, 30))):
            self.assertEqual(frame([track(1, box, score=score)], [raw],
                                   extent="visible", scored=scored)[1], box)
        for bad in ({"extent": "unknown"}, {"size": 0}, {"scored": 1}, {"raw": [(0, 1, 0, 3)]}):
            with self.assertRaises(ValueError):
                frame([track(1, box)], **bad)
