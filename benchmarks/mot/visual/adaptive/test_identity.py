"""Tests for appearance checks when the same internal ID returns."""

import unittest

import numpy as np

from .identity import DIM, Identity, describe


def rows(*ids):
    data = np.zeros((len(ids), 13))
    data[:, 1] = ids
    data[:, 8:12] = [5, 0, 35, 100]
    return data


def crop(level):
    return np.full((100, 40, 3), level, dtype=np.uint8)


def step(state, *levels):
    data = rows(*range(1, len(levels) + 1))
    features = np.array([describe(crop(level), rows(1))[0] for level in levels]).reshape(-1, DIM)
    return state.update(data, None, None, None, features)


class IdentityTests(unittest.TestCase):
    def test_current_raw_crop_empty_and_clipped(self):
        image = crop(0)
        self.assertEqual(describe(image, rows()).shape, (0, DIM))
        data = rows(1, 2)
        data[1, 8] = -20
        descriptor = describe(image, data)
        self.assertEqual(descriptor.shape, (2, DIM))
        self.assertEqual(descriptor[0, 7], 1)
        self.assertFalse(descriptor[1].any())
        with self.assertRaises(ValueError):
            describe(image.astype(float), data)

    def test_only_reject_first_return_with_consistent_disagreement(self):
        state = Identity(40, 100, 10)
        for _ in range(3):
            self.assertTrue(step(state, 25, 135).all())
        for _ in range(2):
            self.assertEqual(step(state).shape, (0,))
        np.testing.assert_array_equal(step(state, 150, 125), [False, True])
        self.assertTrue(step(state, 150, 125).all())

    def test_short_or_expired_gap_and_short_history_abstain(self):
        for observations, blanks in ((2, 3), (3, 1), (3, 25)):
            state = Identity(40, 100, 10)
            for _ in range(observations):
                step(state, 30)
            for _ in range(blanks):
                step(state)
            self.assertTrue(step(state, 200)[0])

    def test_one_changed_band_or_one_recent_match_abstains(self):
        state = Identity(40, 100, 10)
        for level in (25, 200, 25):
            step(state, 25, level)
        step(state)
        step(state)
        image = crop(25)
        image[14:39] = 200
        features = np.vstack([describe(image, rows(1)), describe(crop(200), rows(2))])
        self.assertTrue(state.update(rows(1, 2), None, None, None, features).all())

    def test_missing_pixels_clear_history(self):
        state = Identity(40, 100, 10)
        for _ in range(3):
            step(state, 25)
        state.update(rows(1), None, None, None, np.zeros((1, DIM)))
        step(state)
        step(state)
        self.assertTrue(step(state, 200)[0])
        with self.assertRaises(ValueError):
            state.update(rows(1), None, None, None, np.empty((0, DIM)))
