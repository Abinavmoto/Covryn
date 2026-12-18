"""Synthetic pixel controls for the sparse continuity experiment."""

import unittest
from unittest.mock import patch

import numpy as np

from . import continuity
from .continuity import Continuity


def scene():
    image = np.empty((64, 64, 3), dtype=np.uint8)
    image[:32, :32] = (0, 0, 240)
    image[32:, :32] = (40, 50, 220)
    image[:32, 32:] = (210, 20, 0)
    image[32:, 32:] = (200, 110, 0)
    return image


def selected():
    rows = np.zeros((2, 13))
    rows[:, 1] = [14, 8100]
    # Deliberately use the opposite boxes for filtered and measured positions.
    rows[:, 8:12] = [[0, 0, 32, 64], [32, 0, 64, 64]]
    rows[:, 2:6] = rows[::-1, 8:12]
    return rows


class ContinuityTests(unittest.TestCase):
    def test_swapped_appearance_is_weak_and_does_not_poison_templates(self):
        model = Continuity(30)
        image, rows = scene(), selected()
        rows.flags.writeable = image.flags.writeable = False
        self.assertTrue(np.isnan(model.update(1, image, rows)).all())
        swapped = np.ascontiguousarray(image[:, ::-1])
        score = model.update(2, swapped, rows)
        self.assertTrue(((score >= 0.0) & (score < model.threshold)).all())
        np.testing.assert_allclose(model.update(3, image, rows[::-1]), [1.0, 1.0])

    def test_unselected_rows_cost_no_crops_and_new_ids_abstain(self):
        model = Continuity(25)
        image, rows = scene(), selected()
        with patch.object(continuity, "_describe", wraps=continuity._describe) as describe:
            model.update(1, image, rows[:1])
            self.assertEqual(model.update(2, None, rows[:0]).shape, (0,))
            score = model.update(3, image, rows[::-1])
            self.assertEqual(describe.call_count, 3)
        self.assertTrue(np.isnan(score[0]))
        self.assertAlmostEqual(score[1], 1.0)

    def test_flat_tiny_and_outside_patches_abstain_without_seeding(self):
        model = Continuity(30)
        image, rows = scene(), selected()
        self.assertTrue(np.isnan(model.update(1, np.zeros_like(image), rows)).all())
        bad = rows.copy()
        bad[:, 8:12] = [[-50, -80, -2, 20], [31, 0, 34, 64]]
        self.assertTrue(np.isnan(model.update(2, image, bad)).all())
        self.assertTrue(np.isnan(model.update(3, image, rows)).all())

    def test_expiry_counts_empty_frames_and_failed_checks(self):
        model = Continuity(1)
        image, rows = scene(), selected()
        model.update(1, image, rows)
        model.update(2, None, rows[:0])
        self.assertTrue((model.update(3, image[:, ::-1], rows) < model.threshold).all())
        self.assertTrue(np.isnan(model.update(4, image, rows)).all())

    def test_trusted_update_uses_one_eighth_of_new_patch(self):
        model = Continuity(30)
        rows = selected()[:1]
        image = scene()
        model.update(1, image, rows)
        prior = model.templates[14][1].copy()
        image[:, :32, 1] += 5
        current = continuity._describe(image, rows[0, 8:12])
        score = model.update(2, image, rows)[0]
        self.assertGreaterEqual(score, 0.80)
        self.assertLess(score, 1.0)
        self.assertAlmostEqual(score, np.minimum(prior, current).sum())
        np.testing.assert_allclose(model.templates[14][1], (7 * prior + current) / 8)

    def test_clock_and_image_contract(self):
        with self.assertRaises(ValueError):
            Continuity(0)
        model = Continuity(30)
        with self.assertRaises(ValueError):
            model.update(1, None, selected())
        model.update(1, scene(), selected())
        with self.assertRaises(ValueError):
            model.update(1, scene(), selected())
