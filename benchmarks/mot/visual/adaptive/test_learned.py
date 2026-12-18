"""Model training, coordinate bounds and empty-frame behaviour."""

import unittest

import numpy as np

from ..repairs.test_policy import sample
from .learned import AXIS, GROUPS, SHAPE, Learned, fit, load_model, pair


class LearnedTests(unittest.TestCase):
    def test_saved_folds(self):
        for group in (*GROUPS, "full"):
            model = load_model(group)
            self.assertEqual(set(model["training"]), set(GROUPS) - {group})
            live = Learned(960, 540, 30, model)
            args = sample(1, (1, 2))
            rows = args[0].copy()
            boxes = live.update(*args)
            np.testing.assert_array_equal(rows, args[0])
            self.assertTrue(np.all(boxes[:, 2:] > boxes[:, :2]))
            self.assertEqual(live.update(*sample(2, ())).shape, (0, 4))

    def test_bounds_and_history_reset(self):
        model = dict(axis=np.full((2, len(AXIS)), 20.), shape=np.zeros((len(SHAPE), 2)))
        model["shape"][0] = 20.
        live = Learned(960, 540, 30, model)
        args = sample(1)
        args[0][:, 8:12] += 5
        box = args[0][0, 2:6]
        pred = live.update(*args)[0]
        size = box[2:] - box[:2]
        np.testing.assert_allclose((pred[2:] - pred[:2]) / size, [1.12, 1.08])
        delta = pred - box
        np.testing.assert_allclose((delta[:2] + delta[2:]) / 2 / size, [.05, .05])
        live.update(*sample(2, ()))
        fresh = Learned(960, 540, 30, model)
        np.testing.assert_array_equal(live.update(*sample(3)), fresh.update(*sample(3)))

    def test_distinct_training_pairs(self):
        boxes = np.array([[1., 2., 6., 9.], [2., 2., 6., 9.], [100., 2., 150., 9.]])
        i, j = pair(boxes, boxes[:1])
        self.assertEqual(i.tolist(), [0])
        self.assertEqual(j.tolist(), [0])

    def test_excluded_labels_cannot_change_fit(self):
        x = np.ones((3, 2, len(AXIS)))
        shape = np.ones((3, len(SHAPE)))
        data = {g: (x, shape, np.ones((3, 4))) for g in GROUPS}
        training = GROUPS[1:]
        expected = fit(data, training)
        data[GROUPS[0]] = (x, shape, np.zeros((3, 4)))
        self.assertEqual(fit(data, training), expected)
