"""Exercise mask conversion without downloading footage or annotations."""

import base64
import unittest
import zlib

import cv2
import numpy as np

from .conveyor_gt import mask_box, rows


def figure(key, x, y):
    pixels = np.zeros((5, 4, 4), dtype=np.uint8)
    pixels[2:5, 1:3, 3] = 255
    ok, png = cv2.imencode(".png", pixels)
    if not ok:
        raise RuntimeError("Unable to encode a synthetic mask")
    data = base64.b64encode(zlib.compress(png.tobytes())).decode("ascii")
    return dict(objectKey=key, geometryType="bitmap",
                geometry=dict(bitmap=dict(data=data, origin=[x, y])))


def document():
    return dict(framesCount=4, size=dict(width=30, height=20),
                objects=[dict(key="p", classTitle="man"), dict(key="s", classTitle="bag")],
                frames=[dict(index=0, figures=[figure("s", 2, 1), figure("s", 6, 2),
                                                figure("p", 4, 4)]),
                        dict(index=2, figures=[figure("s", 8, 4)])])


class ConveyorTests(unittest.TestCase):
    def test_union_same_key_and_tight_alpha_bounds(self):
        # A pair of mask fragments produces just one bounding box for ID 1.
        self.assertEqual(list(rows(document(), "bag", 4)),
                         [(1, 1, 4, 4, 6, 4, 1, 1, 1), (3, 1, 10, 7, 2, 3, 1, 1, 1)])
        self.assertEqual(list(rows(document(), "man", 4)), [(1, 1, 6, 7, 2, 3, 1, 1, 1)])

    def test_cutoff_and_invalid_data(self):
        self.assertEqual(len(list(rows(document(), "bag", 2))), 1)
        with self.assertRaises(ValueError):
            list(rows(document(), "bag", 5))
        with self.assertRaises(ValueError):
            mask_box(figure("s", 29, 1)["geometry"]["bitmap"], (30, 20))
        doc = document()
        doc["frames"].append(doc["frames"][0])
        with self.assertRaises(ValueError):
            list(rows(doc, "bag", 4))
