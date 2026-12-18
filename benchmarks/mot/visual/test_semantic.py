"""No camera, network or ONNX weights required."""

import unittest

import numpy as np

from .semantic import Semantic, _crop, _person_score, _visible

try:
    import cv2
except ImportError:
    cv2 = None


def _rows(boxes):
    return np.array([[1, i, *b, 1, .99, *b, 2] for i, b in enumerate(boxes)], dtype=float)


class Geometry(unittest.TestCase):
    def test_visibility_boundaries(self):
        self.assertTrue(_visible((-4, 0, 4, 16), 40, 100))
        self.assertFalse(_visible((-5, 0, 3, 16), 40, 100))
        self.assertFalse(_visible((0, 0, 7, 40), 40, 100))
        self.assertFalse(_visible((0, 0, 32, 15), 40, 100))

    def test_only_matching_people_count(self):
        target = (0, 0, 32, 64)
        detections = [dict(class_id=1, bbox=target, confidence=.95),
                      dict(class_id=0, bbox=(0, 0, 15, 64), confidence=.96),
                      dict(class_id=0, bbox=(0, 0, 16, 64), confidence=.21)]
        self.assertEqual(_person_score(target, detections), .21)


@unittest.skipIf(cv2 is None, "OpenCV required for crop checks")
class SemanticTests(unittest.TestCase):
    def setUp(self):
        self.image = np.random.default_rng(42).integers(256, size=(240, 360, 3), dtype=np.uint8)

    def test_context_and_shape(self):
        patch, b = _crop(self.image, (0, 0, 32, 64), 64, 128)
        self.assertEqual(patch.shape, (128, 64, 3))
        np.testing.assert_allclose(b, [8, 16, 56, 112])
        _, b = _crop(self.image, (25, 10, 57, 42), 64, 128)
        np.testing.assert_allclose(b, [8, 40, 56, 88])

    def test_mosaic_order_and_partial_batch(self):
        calls = []

        class Detector:
            def detect(self, tile, threshold):
                calls.append((tile.shape, threshold))
                return [dict(class_id=0, bbox=[13, 26, 91, 182], confidence=.88)]

        policy = object.__new__(Semantic)
        policy.detector = Detector()
        policy.threshold = .1
        rows = _rows([(i, 40, i + 32, 104) for i in range(290, 0, -30)])
        rows.flags.writeable = False
        out = policy.update(1, self.image, rows)
        self.assertEqual(calls, [((416, 416, 3), .1)] * 2)
        self.assertEqual(out.tolist(), [0., .88, 0., 0., 0., 0., 0., 0., 0., .88])
        np.testing.assert_array_equal(policy.update(2, self.image, rows[::-1]), out[::-1])

    @unittest.skipUnless(hasattr(cv2, 'HOGDescriptor'), "OpenCV HOG required")
    def test_hog_margin_and_abstention(self):
        policy = Semantic(25)
        rows = _rows([(50, 50, 82, 114), (0, 0, 7, 25)])
        rows.flags.writeable = False
        before = self.image.copy()
        out = policy.update(1, self.image, rows)
        patch, _ = _crop(self.image, rows[0, 2:6], 64, 128)
        coeff = cv2.HOGDescriptor.getDefaultPeopleDetector()
        margin = cv2.HOGDescriptor().compute(patch).ravel() @ coeff[:-1] + coeff[-1]
        self.assertAlmostEqual(out[0], 1. / (1. + np.exp(-margin)), places=5)
        self.assertTrue(np.isnan(out[1]))
        np.testing.assert_array_equal(self.image, before)
        self.assertEqual(policy.update(2, None, rows[:0]).shape, (0,))
        with self.assertRaises(ValueError):
            policy.update(3, None, rows)
