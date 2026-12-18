"""A weak strip alone is not enough to withhold a report."""

import unittest

import numpy as np

from .neighbours import keep


def report(identity, x, w, score=.8, age=30, y=0):
    b = (x, y, x+w, y+100)
    return [30, identity, *b, 1, score, *b, age]


class NeighbourTests(unittest.TestCase):
    def test_two_older_tracks_both_cover_the_candidate(self):
        a, b, c = report(1, 0, 50), report(2, 40, 25, .3, 5), report(3, 55, 60)
        for entries in ([a, b, c], [c, a, b], [b, c, a]):
            rows = np.array(entries)
            np.testing.assert_array_equal(rows[~keep(rows), 1], [2])

    def test_one_side_displacement_youth_and_low_score_do_not_qualify(self):
        a, b = report(1, 0, 50), report(2, 40, 25, .3, 5)
        for entries in ([a, b], [a, b, report(3, 55, 60, age=3)],
                        [a, b, report(3, 55, 60, score=.5)], [a, b, report(3, 55, 60, y=50)],
                        [a, b, report(3, 59, 60)]):
            self.assertTrue(keep(np.array(entries)).all())
        self.assertTrue(keep(np.empty((0, 13))).all())
