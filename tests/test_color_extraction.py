"""Pixel sampling tests that need neither detector weights nor a camera."""

from contextlib import redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from examples.connectors.appearance import sample_colors

try:
    import cv2
except ModuleNotFoundError:
    cv2 = None


def row(*box, confidence=0.9):
    return dict(bbox=list(box), confidence=confidence, class_id=41)


class ColorExtractionTests(unittest.TestCase):
    def test_excludes_shared_pixels_even_when_most_of_the_box_is_hidden(self):
        image = np.full((80, 56, 3), [30, 40, 210], np.uint8)
        image[:, 16:] = [210, 80, 20]
        rows = [row(0, 0, 40, 80), row(16, 0, 56, 80, confidence=0.35)]
        colors = [[210, 40, 30], [20, 80, 210]]
        self.assertEqual(sample_colors(image, rows), colors)
        self.assertEqual(sample_colors(image, rows[::-1]), colors[::-1])
        rows[1]["confidence"] = 0.349
        self.assertEqual(sample_colors(image, rows)[0], colors[1])

    def test_minimum_coverage_and_half_open_edges(self):
        image = np.full((10, 10, 3), 24, np.uint8)
        subject = row(0, 0, 10, 10)
        # Only the nine pixels x=9 remain. A tenth of a pixel covers them too.
        self.assertEqual(sample_colors(image, [subject, row(1, 1, 9, 10)]),
                         [[24, 24, 24], None])
        self.assertEqual(sample_colors(image, [subject, row(1, 1, 9.1, 10)]), [None, None])
        self.assertEqual(sample_colors(image, [subject, subject]), [None, None])
        self.assertEqual(sample_colors(image, [row(0, 0, 9.99, 10)]), [None])

    def test_grid_clipping_and_even_per_channel_median(self):
        image = np.zeros((10, 10, 3), np.uint8)
        image[:, :, 0] = np.arange(10)
        image[:, :, 1] = np.arange(10)[:, None]
        image[:, :, 2] = 255 - np.arange(10)
        # Remove the first column. Blue median is 5.5, red median is 249.5.
        rows = [row(-2, -1, 14, 15), row(1, 0, 2, 10)]
        self.assertEqual(sample_colors(image, rows), [[249, 5, 5], None])
        self.assertEqual(sample_colors(image, []), [])
        with self.assertRaises(ValueError):
            sample_colors(image, [row(0, 1, float("nan"), 10)])
        with self.assertRaises(ValueError):
            sample_colors(image[:, :, 0], rows)

    @unittest.skipUnless(cv2 is not None, "requires optional OpenCV")
    def test_cli_opt_in_samples_before_annotation_and_records_method(self):
        from examples.connectors import detect

        with tempfile.TemporaryDirectory() as tmp, patch.object(detect, "NanoDet") as model:
            src = Path(tmp) / "cup.png"
            self.assertTrue(cv2.imwrite(str(src), np.full((32, 32, 3), [10, 40, 120], np.uint8)))
            for enabled in (False, True):
                out = Path(tmp) / str(enabled)
                model.return_value.detect.return_value = [row(0, 0, 20, 20), row(24, 24, 30, 30)]
                args = ["--image", str(src), "--backend", "opencv", "--output-dir", str(out),
                        "--annotate"]
                with redirect_stdout(io.StringIO()):
                    detect.main(args + (["--appearance"] if enabled else []))
                frame = json.loads((out / "detections.jsonl").read_text())
                manifest = json.loads((out / "manifest.json").read_text())
                if enabled:
                    self.assertEqual([r["appearance_rgb"] for r in frame["detections"]],
                                     [[120, 40, 10], None])
                    self.assertEqual(manifest["appearance"]["method"], "median_rgb_9x9_v1")
                else:
                    self.assertNotIn("appearance", manifest)
                    self.assertNotIn("appearance_rgb", frame["detections"][0])
