"""Check replay-only box refinement against the original online records."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

from covryn import count, replay


def recording():
    # Two distinct paths, shuffled input order, one missing frame and 2x pixels.
    for i, frame in enumerate(count.demo()):
        frame.update(frame_size=[832, 512], timestamp_s=7 + i / 10)
        x = 180 + 4 * i + (i % 2) * 2
        rows = [dict(bbox=[u, 160, u + 64, 240], confidence=0.9, class_id=1)
                for u in (x, 730 - x)]
        frame["detections"] = [] if i == 6 else (rows[::-1] if i % 2 else rows)
        yield frame


def run(path, *flags):
    out = io.StringIO()
    with redirect_stdout(out):
        replay.main([str(path), "--video-fps", "10", *flags])
    return [json.loads(line) for line in out.getvalue().splitlines()]


class ReplayRefinementTests(unittest.TestCase):
    def test_only_supported_replay_profiles_accept_refine(self):
        fps = ["--video-fps", "10"]
        for main, flags in (
            (replay.main, []),
            (replay.main, fps),
            (replay.main, [*fps, "--unscored"]),
            (replay.main, [*fps, "--dense"]),
            (replay.main, [*fps, "--observation-recovery"]),
            (count.main, [*fps, "--shared-motion"]),
        ):
            err = io.StringIO()
            with self.subTest(main=main, flags=flags), redirect_stderr(err):
                with self.assertRaises(SystemExit) as exc:
                    main(["missing.jsonl", "--refine", *flags])
                self.assertEqual(exc.exception.code, 2)
                self.assertIn("--refine", err.getvalue())
                self.assertNotIn("No such file", err.getvalue())

    def test_pairs_exact_detection_rows_in_source_pixels(self):
        rows = list(recording())
        session = replay.Session(video_fps=10, shared_motion=True)
        for t, pairs, frame in replay._refinement_inputs(session, rows):
            self.assertEqual(t, rows[frame["frame_id"]]["timestamp_s"])
            self.assertNotIn("refinement", frame)
            links = {a["track_id"]: a["detection_index"] for a in frame["associations"]}
            for track in frame["tracks"]:
                k = track["id"]
                if track["confirmed"] and track["observed"]:
                    raw = rows[frame["frame_id"]]["detections"][links[k]]["bbox"]
                    self.assertEqual(pairs[k], (tuple(track["bbox"]), tuple(raw)))
                else:
                    self.assertNotIn(k, pairs)

    def test_refinement_preserves_online_output_and_stops_at_gap_and_end(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in recording()), encoding="utf-8")
            for flags in (["--shared-motion"], ["--unscored", "--dense"]):
                online = run(path, *flags)
                refined = run(path, *flags, "--refine")
                self.assertEqual(len(refined), 13)
                changed = False
                for frame in refined:
                    self.assertEqual(frame.pop("refinement"), "fixed_lag_4")
                    i = frame["frame_id"]
                    for track in frame["tracks"]:
                        if track["confirmed"] and track["observed"]:
                            box = track.pop("refined_bbox")
                            used = track.pop("refinement_frames")
                            self.assertEqual(used, min(4, (5 if i < 6 else 12) - i))
                            if not used:
                                self.assertEqual(box, track["bbox"])
                            changed |= box != track["bbox"]
                self.assertTrue(changed)
                self.assertEqual(refined, online)

    def test_default_replay_output_is_unchanged_without_refine(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "input.jsonl"
            rows = list(recording())
            path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            cases = (
                [],
                ["--video-fps", "10"],
                ["--video-fps", "10", "--shared-motion"],
                ["--video-fps", "10", "--unscored", "--dense"],
            )
            for flags in cases:
                with self.subTest(flags=flags):
                    out = io.StringIO()
                    with redirect_stdout(out):
                        replay.main([str(path), *flags])
                    text = out.getvalue()
                    self.assertNotIn("refinement", text)
                    self.assertNotIn("refined_bbox", text)
                    self.assertNotIn("refinement_frames", text)
                    frames = [json.loads(line) for line in text.splitlines()]
                    session = replay.Session(
                        video_fps=10 if "--video-fps" in flags else None,
                        unscored="--unscored" in flags,
                        dense="--dense" in flags,
                        shared_motion="--shared-motion" in flags,
                    )
                    expected = [session.update(row) for row in rows]
                    self.assertEqual(frames, expected)
                    self.assertEqual(
                        [track["id"] for frame in frames for track in frame["tracks"]],
                        [track["id"] for frame in expected for track in frame["tracks"]],
                    )
