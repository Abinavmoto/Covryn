"""Check opt-in video tracking through the installed replay and counting APIs."""

from contextlib import redirect_stderr, redirect_stdout
from dataclasses import asdict
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from covryn import MultiObjectTracker, count, replay


def crossing():
    """One steady crossing with a 2x source image and a nonzero time origin."""
    for i, row in enumerate(count.demo()):
        x = 184 + 4 * i
        row.update(timestamp_s=7 + i / 10, frame_size=[832, 512])
        row["detections"][0]["bbox"] = [2 * x - 24, 180, 2 * x + 24, 260]
        yield row


def run_cli(main, args):
    out, err = io.StringIO(), io.StringIO()
    with redirect_stdout(out), redirect_stderr(err):
        main(args)
    return [json.loads(line) for line in out.getvalue().splitlines()], err.getvalue()


class VideoReplayTests(unittest.TestCase):
    def test_video_profile_on_conveyor_controls(self):
        from benchmarks.detection import occlusion

        with patch.object(occlusion, "make_tracker", lambda: replay.make_tracker(video_fps=10)):
            report = occlusion.report()
        for key, switches in (("short_gaps", 0), ("expired", 1), ("crossing", 2)):
            scene = report[key]
            self.assertEqual(scene["covryn"]["matched"], scene["detections"])
            self.assertEqual(scene["covryn"]["id_switches"], switches)

    def test_default_output_has_no_profile_fields(self):
        result = replay.Session().update(next(crossing()))
        self.assertEqual(set(result), {
            "stream_id", "session_id", "frame_id", "timestamp_s", "frame_size",
            "tracks", "associations",
        })
        self.assertEqual(count.DirectionalCounter().rule, {
            "line_x": 0.5, "band": 0.01, "max_event_gap_s": 0.5, "class_id": None,
        })

    def test_replay_uses_recorded_time_and_one_reference_scale(self):
        session = replay.Session(video_fps=10)
        direct = MultiObjectTracker.for_video(width=416, height=416, fps=10)
        for row in crossing():
            if row["frame_id"] == 3:
                row["timestamp_s"] += 0.025
            det = row["detections"][0]
            tracks = direct.update(
                row["timestamp_s"], [[v / 2 for v in det["bbox"]]],
                scores=[det["confidence"]], class_ids=[det["class_id"]],
            )
            result = session.update(row)
            self.assertEqual(result["timestamp_s"], row["timestamp_s"])
            self.assertEqual(result["tracker_profile"], "video")
            self.assertEqual(result["video_fps"], 10.0)
            self.assertEqual(result["associations"], [asdict(a) for a in direct.associations()])
            expected = []
            for track in tracks:
                state = asdict(track)
                state["bbox"] = [v * 2 for v in track.bbox]
                state["velocity_x"] *= 2
                state["velocity_y"] *= 2
                expected.append(state)
            self.assertEqual(result["tracks"], expected)

    def test_cli_provenance_changes_event_id_for_the_same_evidence(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "rows.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in crossing()), encoding="utf-8")
            args = [str(path), "--video-fps", "10"]
            replayed, err = run_cli(replay.main, args)
            self.assertEqual(err, "")
            self.assertEqual(len(replayed), 13)
            events, summary = run_cli(count.main, args)
            event, = events
            self.assertEqual(event["rule"], json.loads(summary)["rule"])
            for key in ("tracker_profile", "video_fps"):
                self.assertEqual(event["rule"][key], replayed[0][key])
            self.assertEqual(event["direction"], "left_to_right")
            self.assertEqual(event["inferred_interval_s"], [7.4, 7.8])
            self.assertEqual(run_cli(count.main, args)[0], events)
            (other,), _ = run_cli(count.main, [str(path), "--video-fps", "11"])
            self.assertEqual(other["start"], event["start"])
            self.assertEqual(other["end"], event["end"])
            self.assertNotEqual(other["event_id"], event["event_id"])

    def test_bad_frame_rates_fail_before_reading_input(self):
        for fps in (0, -1, float("inf"), float("nan")):
            for factory in (replay.make_tracker, replay.Session, count.DirectionalCounter):
                with self.subTest(factory=factory, fps=fps), self.assertRaises(ValueError):
                    factory(video_fps=fps)
            for main, args in ((replay.main, ["missing.jsonl"]), (count.main, ["--demo"])):
                out, err = io.StringIO(), io.StringIO()
                with self.subTest(main=main, fps=fps), redirect_stdout(out), redirect_stderr(err):
                    with self.assertRaises(SystemExit) as exc:
                        main([*args, "--video-fps", str(fps)])
                    self.assertEqual(exc.exception.code, 2)
                    self.assertEqual(out.getvalue(), "")
                    self.assertNotIn("Traceback", err.getvalue())
                    self.assertNotIn("No such file", err.getvalue())


if __name__ == "__main__":
    unittest.main()
