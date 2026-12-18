"""Generated images only. No weights, video or annotations required."""

import unittest

import numpy as np

from .ink import Ink


def rows(frame, key=5, box=(48, 20, 96, 100)):
    values = np.array([[frame, key, 0, 0, 2, 2, 1, .8, *box, 1]], dtype=float)
    values.flags.writeable = False
    return values


def image(contrast, shift=0):
    # Nonuniform background is predictable along a row, including the
    # area formerly covered by the object.
    y, x = np.indices((120, 160))
    base = 30 + shift + x // 2 + y // 3
    pixels = np.repeat(base[:, :, None], 3, axis=2)
    pixels[20:100, 48:96] += contrast
    pixels = pixels.astype(np.uint8)
    pixels.flags.writeable = False
    return pixels


class InkTests(unittest.TestCase):
    def test_erasure_with_exposure_shift_and_reappearance(self):
        check = Ink(25)
        self.assertTrue(np.isnan(check.update(1, image(60), rows(1))[0]))
        self.assertGreater(check.update(2, image(60, 8), rows(2))[0], .9)
        self.assertLess(check.update(3, image(0, 8), rows(3))[0], check.threshold)
        self.assertGreater(check.update(4, image(60), rows(4))[0], .9)

    def test_absolute_and_relative_conditions(self):
        for previous, remaining, weak in ((36, 6, True), (36, 11, False), (80, 14, False)):
            with self.subTest(previous=previous, remaining=remaining):
                check = Ink(25)
                check.update(1, image(previous), rows(1))
                support = check.update(2, image(remaining), rows(2))
                self.assertEqual(bool(support[0] < check.threshold), weak)

    def test_cuts_weak_references_and_unrelated_ids_abstain(self):
        check = Ink(25)
        check.update(1, image(50), rows(1))
        self.assertTrue(np.isnan(check.update(2, image(0), rows(2, key=6))[0]))
        self.assertTrue(np.isnan(check.update(3, image(0, 40), rows(3))[0]))
        self.assertTrue(np.isnan(check.update(4, image(0), rows(4))[0]))
        check.update(5, image(10), rows(5))
        self.assertTrue(np.isnan(check.update(6, image(0), rows(6))[0]))

    def test_sparse_selection_and_expiry(self):
        check = Ink(3)
        check.update(1, image(60), rows(1))
        for frame in (2, 3):
            self.assertEqual(check.update(frame, None, np.empty((0, 13))).shape, (0,))
        self.assertLess(check.update(4, image(0), rows(4))[0], check.threshold)
        self.assertTrue(np.isnan(check.update(5, image(0), rows(5))[0]))
        self.assertEqual(check.witness, {})

    def test_same_contrast_impostor_can_pass(self):
        # A different object with inverted contrast has equal residual
        # magnitude. This verifier cannot establish identity.
        check = Ink(25)
        check.update(1, image(50), rows(1))
        self.assertGreater(check.update(2, image(-50), rows(2))[0], .9)

    def test_partial_or_small_box_abstains(self):
        for box in ((0, 20, 48, 100), (48, 20, 56, 100), (48, 20, 96, 130)):
            check = Ink(25)
            check.update(1, image(60), rows(1))
            self.assertTrue(np.isnan(check.update(2, image(0), rows(2, box=box))[0]))

    def test_rejects_reordered_updates(self):
        check = Ink(25)
        check.update(1, image(60), rows(1))
        with self.assertRaises(ValueError):
            check.update(1, image(0), rows(1))
        with self.assertRaises(ValueError):
            check.update(2, None, rows(2))
