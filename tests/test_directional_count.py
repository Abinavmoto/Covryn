"""Exercise the actual Covryn tracker and crossing CLI with small generated inputs."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

from examples.connectors.count import DirectionalCounter, demo, main


def frames(xs):
    for i, x in enumerate(xs):
        row = next(demo())
        row.update(frame_id=i, timestamp_s=i / 10)
        if x is None:
            row["detections"] = []
        else:
            row["detections"][0]["bbox"] = [x - 12, 90, x + 12, 130]
        yield row


def replay(rows, **options):
    counter = DirectionalCounter(**options)
    return [event for row in rows for event in counter.update(row)]


class CrossingTests(unittest.TestCase):
    def test_round_trip_matches_hand_labels_and_is_deterministic(self):
        events = replay(demo())
        self.assertEqual(events, replay(demo()))
        actual = [(e["direction"], e["track_id"], e["start"]["frame_id"], e["end"]["frame_id"],
                   e["inferred_interval_s"]) for e in events]
        self.assertEqual(actual, [
            ("left_to_right", 1, 2, 5, [0.2, 0.5]),
            ("right_to_left", 1, 8, 11, [0.8, 1.1]),
        ])
        self.assertEqual(len({e["event_id"] for e in events}), 2)
        self.assertEqual(events[0]["end"]["center_px"], [220, 110])
        self.assertEqual(replay(demo(), line_x=0.75), [])
        self.assertEqual(replay(demo(), class_id=39), [])

    def test_ignore_predictions_birth_and_jitter(self):
        for path in ([199, 218, 220], [180, 188, 196, 204, 212, None, None],
                     [195, 200, 205, 210, 208, 205, 212, 204, 201], [None] * 8):
            with self.subTest(path=path):
                self.assertEqual(replay(frames(path)), [])

    def test_one_event_per_id_per_direction(self):
        events = replay(frames([196, 197, 217, 198, 215]))
        self.assertEqual([e["direction"] for e in events], ["left_to_right", "right_to_left"])

    def test_observation_gap_and_expiry(self):
        short = [196, 197, None, 215]
        self.assertEqual(replay(frames(short))[0]["inferred_interval_s"], [0.1, 0.3])
        path = [196, 197] + [None] * 6 + [215]
        self.assertEqual(replay(frames(path)), [])
        event, = replay(frames(path), max_event_gap_s=0.7)
        self.assertEqual(event["end"]["stage"], "reactivation")
        expired = [196, 197] + [None] * 16 + [215, 216]
        self.assertEqual(replay(frames(expired), max_event_gap_s=3), [])

    def test_weak_observation_with_original_row_indices(self):
        rows = list(frames([196, 197, 215]))
        rows[-1]["detections"][0]["confidence"] = 0.20
        rows[-1]["detections"].insert(0, dict(bbox=[1, 2, 3, 4], confidence=0.11, class_id=39))
        # An external association is never treated as fresh evidence.
        rows[-1]["associations"] = [dict(detection_index=1, track_id=98)]
        event, = replay(rows, class_id=41)
        self.assertEqual(event["track_id"], 1)
        self.assertEqual(event["start"]["detection_index"], 0)
        self.assertEqual(event["end"]["detection_index"], 1)
        self.assertEqual(event["end"]["stage"], "low_confidence")

    def test_independent_sessions_and_failed_frame(self):
        rows = list(frames([196, 197, 215]))
        first = DirectionalCounter()
        first.update(rows[0])
        first.update(rows[1])
        with self.assertRaises(ValueError):
            first.update(dict(rows[2], session_id="next"))
        event, = first.update(rows[2])
        new, = replay(dict(row, session_id="next") for row in rows)
        self.assertEqual(new["track_id"], event["track_id"])
        self.assertNotEqual(new["event_id"], event["event_id"])

    def test_invalid_settings(self):
        for options in (dict(line_x=1), dict(line_x=0.25, band=0.25), dict(band=-0.1),
                        dict(max_event_gap_s=float("nan")), dict(max_event_gap_s=0),
                        dict(class_id=-1)):
            with self.subTest(options=options), self.assertRaises(ValueError):
                DirectionalCounter(**options)

    def test_cli_outputs_and_failure_status(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "detections.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in demo()), encoding="utf-8")
            out, err = io.StringIO(), io.StringIO()
            with redirect_stdout(out), redirect_stderr(err):
                main([str(path), "--class-id", "41"])
            self.assertEqual(list(map(json.loads, out.getvalue().splitlines())), replay(demo(), class_id=41))
            self.assertEqual(json.loads(err.getvalue())["counts"], {"left_to_right": 1, "right_to_left": 1})
            path.write_text("{}", encoding="utf-8")
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as exc:
                main([str(path)])
            self.assertNotEqual(exc.exception.code, 0)


if __name__ == "__main__":
    unittest.main()
