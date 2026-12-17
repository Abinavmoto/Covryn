"""Synthetic fixtures for the optional CPU detector and detector-free replay."""

from argparse import Namespace
from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from examples.connectors.replay import SCHEMA, Session
from examples.multi_object_tracking import read_frames

try:
    import cv2
except ModuleNotFoundError:
    cv2 = None
else:
    from examples.connectors import detect, nanodet, yolox


def packet(i, *scores):
    return dict(
        schema_version=SCHEMA, frame_id=i, timestamp_s=i / 10,
        stream_id="fixture", session_id="one", frame_size=[832, 416],
        detections=[dict(bbox=[10, 20, 110, 220], class_id=39, confidence=score)
                    for score in scores],
    )


class ReplayTests(unittest.TestCase):
    def test_weak_update_reuses_exact_id_and_predictions_have_no_link(self):
        session = Session()
        first = session.update(packet(0, 0.12, 0.85))
        link, = first["associations"]
        self.assertEqual(link["detection_index"], 1)
        self.assertEqual(first["tracks"][0]["bbox"], [10, 20, 110, 220])
        strong = session.update(packet(1, 0.90))
        self.assertTrue(strong["tracks"][0]["confirmed"])
        weak = session.update(packet(2, 0.13))
        self.assertEqual(weak["associations"], [
            dict(detection_index=0, track_id=link["track_id"], stage="low_confidence")
        ])
        missed = session.update(packet(3))
        self.assertFalse(missed["tracks"][0]["observed"])
        self.assertFalse(missed["associations"])

    def test_rejects_clock_reset_gap_or_changed_source_before_update(self):
        session = Session()
        session.update(packet(0))
        for bad in ({"timestamp_s": 0}, {"timestamp_s": float("nan")}, {"frame_id": 2},
                    {"frame_size": [400, 100]}, {"session_id": "next"}, {"stream_id": ""}):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                session.update({**packet(1), **bad})
        self.assertEqual(session.update(packet(1))["frame_id"], 1)


def heads():
    return [np.zeros((1, n * n, c), np.float32) for n in (52, 26, 13) for c in (80, 32)]


@unittest.skipUnless(cv2 is not None, "requires optional OpenCV")
class DetectorTests(unittest.TestCase):
    def test_portrait_and_landscape_geometry_with_odd_padding(self):
        for w, h in ((913, 377), (377, 913)):
            image = np.full((h, w, 3), [10, 20, 30], dtype=np.uint8)
            blob, shape = nanodet.preprocess(image)
            self.assertEqual(blob.shape, (1, 3, 416, 416))
            np.testing.assert_allclose(blob[0, :, 208, 208], (
                np.array([30, 20, 10], dtype=np.float32) - nanodet.MEAN
            ) / nanodet.STD)
            sx, sy = shape.resized_width, shape.resized_height
            known = [[0, 0, w, h], [17, 35, 100, 191]]
            scale = np.array([sx / w, sy / h] * 2)
            padded = known * scale + [shape.left, shape.top] * 2
            np.testing.assert_allclose(shape.restore(padded), known, rtol=0, atol=1e-9)
            np.testing.assert_allclose(shape.restore([[-1, -1, 417, 417]]), [known[0]])

    def test_score_floor_head_order_dfl_and_class_aware_suppression(self):
        outputs = heads()
        geometry = nanodet.Geometry(416, 416, 416, 416, 0, 0)
        self.assertEqual(nanodet.decode(outputs, geometry), [])
        idx = 52 * 10 + 10
        for offset, cls, score in ((0, 39, 0.85), (1, 39, 0.7), (2, 41, 0.1), (3, 9, 0.09)):
            outputs[0][0, idx + offset, cls] = score
        rows = nanodet.decode(reversed(outputs), geometry)
        self.assertEqual([nanodet.CLASSES[r["class_id"]] for r in rows], ["bottle", "cup"])
        self.assertEqual(rows[0]["bbox"], [55.5, 55.5, 111.5, 111.5])
        with self.assertRaises(ValueError):
            nanodet.decode(outputs[:-1], geometry)
        outputs[0][0, 0, 0] = np.nan
        with self.assertRaises(ValueError):
            nanodet.decode(outputs, geometry)

    def test_stable_capacity_limit_counts_omitted_survivors(self):
        outputs = heads()
        geometry = nanodet.Geometry(416, 416, 416, 416, 0, 0)
        outputs[0][0, :260, 10] = 0.45
        outputs[0][0, 260, 1] = 0.88
        stats = {}
        rows = nanodet.decode(outputs, geometry, iou=1, stats=stats)
        self.assertEqual(len(rows), 256)
        self.assertEqual(stats["capacity_drops"], 5)
        self.assertEqual(rows[0]["class_id"], 1)
        self.assertEqual(rows[1]["bbox"], [0, 0, 31.5, 31.5])

    def test_empty_frame_and_failed_inference_have_distinct_outputs(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(detect, "NanoDet") as ctor:
            folder = Path(tmp)
            image = folder / "frame.png"
            self.assertTrue(cv2.imwrite(str(image), np.zeros((80, 120, 3), np.uint8)))
            args = ["--image", str(image), "--backend", "opencv", "--annotate", "--output-dir"]
            good = folder / "good"
            ctor.return_value.detect.return_value = []
            with redirect_stdout(io.StringIO()):
                detect.main(args + [str(good)])
            frame, = read_frames(good / "detections.jsonl")
            self.assertEqual(frame.detections, ())
            self.assertTrue((good / "000000.jpg").exists())
            bad = folder / "bad"
            ctor.return_value.detect.side_effect = ValueError("inference failed")
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                detect.main(args + [str(bad)])
            self.assertEqual((bad / "detections.jsonl").stat().st_size, 0)
            manifest = json.loads((bad / "manifest.json").read_text())
            self.assertEqual(manifest["stop"], "error")
            self.assertEqual(manifest["failed_frame_id"], 0)

    def test_bad_weights_refused_before_loading(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "wrong.onnx"
            path.write_bytes(b"truncated")
            with self.assertRaisesRegex(ValueError, "pinned"):
                nanodet.NanoDet(path)

    def test_webcam_capture_clock_and_cleanup(self):
        args = Namespace(image=None, webcam=0, max_frames=2)
        with patch.object(cv2, "VideoCapture") as capture, patch.object(
            detect, "monotonic", side_effect=[12, 12.5, 13.25],
        ):
            device = capture.return_value
            device.read.return_value = (True, np.zeros((2, 2, 3), np.uint8))
            info = {}
            self.assertEqual([ts for ts, _ in detect.frames(args, info)], [0.5, 1.25])
            self.assertEqual(info["stop"], "max_frames")
            device.release.assert_called_once()

    def test_early_decode_failure_stops_instead_of_emitting_an_empty_frame(self):
        args = Namespace(image=None, webcam=None, video="clip.avi", fps=10, max_frames=None)
        with patch.object(cv2, "VideoCapture") as capture:
            device = capture.return_value
            device.get.return_value = 3
            device.read.side_effect = [(True, np.zeros((2, 2, 3), np.uint8)), (False, None)]
            frames = detect.frames(args, {})
            self.assertEqual(next(frames)[0], 0)
            with self.assertRaisesRegex(ValueError, "unexpectedly"):
                next(frames)
            device.release.assert_called_once()

    def test_yolox_decodes_objectness_times_class_and_bottom_padding(self):
        model = object.__new__(yolox.YoloXNano)
        model.grid = np.array([[10, 10, 8], [5, 32, 8]], np.float32)
        raw = np.zeros((1, 2, 85), np.float32)
        raw[0, :, 4] = 0.5
        raw[0, :, 5 + 41] = 0.75
        model.net = Mock()
        model.net.run.return_value = [raw]
        image = np.full((416, 832, 3), [13, 19, 35], np.uint8)
        self.assertEqual(model.detect(image), [
            dict(bbox=[152, 152, 168, 168], class_id=41, confidence=0.375)
        ])
        tensor = model.net.run.call_args.args[1]["images"]
        np.testing.assert_array_equal(tensor[0, :, 0, 0], [13, 19, 35])
        np.testing.assert_array_equal(tensor[0, :, 208, 0], [114, 114, 114])
