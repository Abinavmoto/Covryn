"""MOT17 conversion, tracker isolation and replay checks without dataset files."""

from io import StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from . import robustness, run
from .run import TRACKERS, build_tracker, covryn_tracker, load_frames, replay, write_frame
from .robustness import factory
from .setup_baselines import sources


class ReplayTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.sequence = self.root / "synthetic"
        (self.sequence / "det").mkdir(parents=True)
        self.detections = self.sequence / "det/det.txt"

    def test_one_based_coordinates_and_empty_frames(self):
        self.detections.write_text("2,-1,10.5,1,9,8,0.5\n")
        rows = list(load_frames(self.detections, 3))
        self.assertEqual([x.shape for x in rows], [(0, 5), (1, 5), (0, 5)])
        np.testing.assert_array_equal(rows[1], [[9.5, 0, 18.5, 8, 0.5]])
        output = StringIO()
        write_frame(output, 2, [[*rows[1][0, :4], 14]])
        self.assertEqual(output.getvalue(), "2,14,10.500000,1.000000,9.000000,8.000000,1,-1,-1,-1\n")

    def test_mot20_placeholders_and_binary_scores(self):
        self.detections.write_text("1,-1,2,3,5,8,0,-1,-1,-1\n1,-1,7,9,3,6,1,-1,-1,-1\n")
        frame, = load_frames(self.detections, 1)
        np.testing.assert_array_equal(frame, [[1, 2, 6, 10, 0], [6, 8, 9, 14, 1]])
        self.detections.write_text("1,-1,2,3,5,8,0,-1,-1,2\n")
        with self.assertRaises(ValueError):
            list(load_frames(self.detections, 1))

    def test_reject_invalid_inputs_and_output_ids(self):
        for row in ["0,-1,1,1,2,2,1", "4,-1,1,1,2,2,1", "1,-1,1,1,0,2,1",
                    "1,-1,1,nan,2,2,1", "1,-1,1,1,2,2,1.1", "1,-1,1,1,2,2"]:
            self.detections.write_text(row)
            with self.assertRaises(ValueError):
                list(load_frames(self.detections, 3))
        for identity in [0, -1, 1.5, 7]:
            with self.assertRaises(ValueError):
                write_frame(StringIO(), 1, [(0, 0, 1, 1, 7), (1, 1, 2, 2, identity)])

    def test_equal_weight_uses_every_box_without_rewriting_source_rows(self):
        raw = np.array([[11., 12., 21., 42., 0.], [60., 30., 70., 50., 1.]])
        raw.flags.writeable = False
        for name in ("bytetrack", "ocsort"):
            with patch.object(robustness, "build_tracker", return_value=lambda x: x):
                copied = factory(name, 25, 640, 480)(raw)
                np.testing.assert_array_equal(copied[:, :4], raw[:, :4])
                np.testing.assert_array_equal(copied[:, 4], [1., 1.])
                self.assertFalse(np.shares_memory(raw, copied))
        for name, count in (("video", 1), ("unscored", 2)):
            update = factory(name, 25, 640, 480)
            self.assertEqual(len(update(raw)), 0)
            self.assertEqual(len(update(raw)), count)
        np.testing.assert_array_equal(raw[:, 4], [0., 1.])

    def test_all_trackers_receive_the_same_immutable_stream(self):
        (self.sequence / "seqinfo.ini").write_text(
            "[Sequence]\nname=synthetic\nseqLength=3\nframeRate=14\nimWidth=640\nimHeight=480\n"
        )
        (self.sequence / "gt").mkdir()
        (self.sequence / "gt/gt.txt").write_text("Used only for the file hash.")
        self.detections.write_text("3,-1,8,8,3,4,.05\n1,-1,7,1,5,4,.9\n1,-1,1,1,2,2,.1\n")
        seen = {}

        def record(name, fps, width, height):
            self.assertEqual((fps, width, height), (14, 640, 480))
            seen[name] = []

            def update(rows):
                self.assertFalse(rows.flags.writeable)
                seen[name].append(rows.tolist())
                return []

            return update

        with patch.object(run, "build_tracker", record), patch.object(
            run, "covryn_tracker", lambda *args: record("covryn", *args)
        ):
            result = replay(self.sequence, self.root / "output")
        self.assertEqual(result["detections"], 3)
        expected = [[[6, 0, 11, 4, .9], [0, 0, 2, 2, .1]], [], [[7, 7, 10, 11, .05]]]
        self.assertEqual(seen, {name: expected for name in TRACKERS})

    def test_covryn_emits_observed_confirmed_boxes_in_source_pixels(self):
        update = covryn_tracker(30, 1920, 1080)
        box = np.array([[64., 20., 110., 70., .95]])
        self.assertEqual(update(box).shape, (0, 5))
        np.testing.assert_allclose(update(box), [[64, 20, 110, 70, 1]])
        self.assertEqual(update(np.empty((0, 5))).shape, (0, 5))
        np.testing.assert_allclose(update(box), [[64, 20, 110, 70, 1]])

    def test_cache_rejects_corrupt_sources_before_import(self):
        path = self.root / "bytetrack"
        path.mkdir()
        (path / "LICENSE").write_text("wrong version")
        with patch.dict("os.environ", COVRYN_MOT_BASELINES=str(self.root)):
            with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                sources("bytetrack")

    def test_pinned_baselines_do_not_share_ids_or_mutate_inputs(self):
        try:
            sources("bytetrack")
            sources("ocsort")
        except FileNotFoundError as error:
            self.skipTest(str(error))
        for name in TRACKERS[1:]:
            first, second = (build_tracker(name, 30, 640, 480) for _ in range(2))
            high = np.array([[200., 35., 315., 185., .96]])
            high.flags.writeable = False
            empty = np.empty((0, 5))
            for tracker in [first, second]:
                np.testing.assert_allclose(tracker(high), [[200, 35, 315, 185, 1]])
                self.assertEqual(tracker(empty).shape, (0, 5))


class SignedScoreTests(unittest.TestCase):
    def test_signed_input_requires_explicit_mapping_and_finite_margins(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "det.txt"
            path.write_text("".join(f"1,-1,1,1,15,20,{score}\n" for score in (-1, 0, 1)))
            with self.assertRaises(ValueError):
                list(load_frames(path, 1))
            frame, = load_frames(path, 1, margins=True)
            np.testing.assert_allclose(frame[:, 4], [1 / (1 + np.e), 0.5, np.e / (1 + np.e)])
            np.testing.assert_array_equal(frame[:, :4], [[0, 0, 15, 20]] * 3)
            for bad in ("-inf", "nan", "inf"):
                path.write_text(f"1,-1,1,1,15,20,{bad}\n")
                with self.assertRaises(ValueError):
                    list(load_frames(path, 1, margins=True))
