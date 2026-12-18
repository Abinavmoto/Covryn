"""Check when each counter can first issue an alert without any future frames."""

from importlib.util import find_spec
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from .events import _crossings
from .linezone import alerts, field_alerts, upstream

SPEC = dict(width=100, height=100, fps=20, frames=6)


def reports(centres):
    return np.array([[frame, 1, x - 4, 36, 10, 10, 1, -1, -1, -1]
                     for frame, x in enumerate(centres, 1) if x is not None], dtype=float)


class AlertTests(unittest.TestCase):
    def test_interpolated_crossing_and_actual_second_observation(self):
        rows = reports([40, 50, 60])
        rows[-1, 3] += 10
        with TemporaryDirectory() as folder:
            path = Path(folder) / "tracks.txt"
            np.savetxt(path, rows, delimiter=",", fmt="%d")
            original = _crossings(path, 100, 100, 20)
            issued = field_alerts(path, rows, original, 100, 100, 20)
        np.testing.assert_allclose(original, [[1, .05, .45]])
        np.testing.assert_allclose(issued, [[1, .10, .50]])


@unittest.skipUnless(find_spec("supervision"), "Optional Supervision wheel required")
class LineZoneTests(unittest.TestCase):
    def test_threshold_anchors_and_prefix(self):
        rows = reports([40, 52, 54, 60, 40, 40])
        streams = alerts(upstream(), rows, SPEC)
        np.testing.assert_allclose(streams["center_1"], [[1, .05, .4], [-1, .20, .4]])
        np.testing.assert_allclose(streams["center_2"], [[1, .10, .4], [-1, .25, .4]])
        np.testing.assert_allclose(streams["corners_1"], [[1, .15, .4], [-1, .20, .4]])
        short = alerts(upstream(), rows[:3], dict(SPEC, frames=3))
        for key, full in streams.items():
            np.testing.assert_array_equal(short[key], full[full[:, 1] <= .10])

    def test_skipped_observations_and_absence_expiry(self):
        rows = reports([40, 60, None, 60, 40, 60])
        streams = alerts(upstream(), rows, SPEC)
        np.testing.assert_allclose(streams["center_2"], [[1, .15, .4]])
        expired = reports([40] + [None] * 30 + [60])
        result = alerts(upstream(), expired, dict(SPEC, frames=32))
        self.assertFalse(any(len(events) for events in result.values()))
