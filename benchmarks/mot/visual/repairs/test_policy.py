"""Causal output invariants. Run without any MOT files or model weights."""

import unittest

import numpy as np

from .experiment import preservation
from .forecast import Forecast
from .policy import METHODS, Repair


def sample(t, ids=(7,), *, risk=.01, score=1., support=np.nan, shift=0.):
    rows = []
    for i, k in enumerate(ids):
        x = 100. + 150 * i + shift
        box = [x, 100., x + 30., 190.]
        rows.append([t, k, *box, 1., score, *box, t + 1])
    z = np.full((len(ids), 5), np.nan)
    z[:, 0] = support
    other = np.full((len(ids), 4), support)
    return np.array(rows, float).reshape(-1, 13), np.full(len(ids), risk), z, other


def live():
    return Repair(960, 540, 30, scored=True)


class PolicyTests(unittest.TestCase):
    def test_single_negative_and_repeated_negative(self):
        model = live()
        model.update(*sample(1))
        for t in (2, 3):
            result = model.update(*sample(t, risk=.95, score=.1, support=0.))
            self.assertTrue(result["locked"].keep[0])
            self.assertTrue(result["observed"].keep[0])
            self.assertEqual(result["cautious"].keep[0], t == 2)
            self.assertEqual(result["disputed"].keep[0], t == 2)
            self.assertFalse(len(result["disputed"].predictions))
        model.update(*sample(4, ()))
        result = model.update(*sample(5, risk=.95, score=.1, support=0.))
        self.assertFalse(result["locked"].keep[0])
        self.assertTrue(result["cautious"].keep[0])

    def test_abstention_is_not_a_unanimous_rejection(self):
        model = live()
        for t in (1, 2, 3):
            args = sample(t, risk=.9, score=.1, support=0.)
            if t == 2:
                args[2][0, 0] = np.nan
            self.assertTrue(model.update(*args)["cautious"].keep[0])

    def test_edge_repairs_only_affected_side_without_mutation(self):
        inputs = sample(1, risk=.6, support=0.)
        row = inputs[0][0]
        row[[2, 4, 8, 10]] = [-3., 27., 0., 27.]
        original = row.copy()
        result = live().update(*inputs)
        np.testing.assert_allclose(result["cautious"].boxes[0], [-4.2, 100., 27., 190.])
        self.assertTrue(result["locked"].keep[0])
        np.testing.assert_array_equal(row, original)
        visible = Repair(960, 540, 30, scored=False).update(*inputs)
        self.assertEqual(visible["edge"].boxes[0, 0], 0.)

    def test_first_admission_uses_proposal_once(self):
        model = live()
        for t in (1, 2):
            args = sample(t, risk=.001)
            args[2][0] = [.9, 108., 100., 138., 190.]
            out = model.update(*args)
            self.assertEqual(out["locked"].boxes[0, 0], 104. if t == 1 else 100.)

    def test_no_retroactive_changes_or_compounded_predictions(self):
        model = live()
        model.update(*sample(1))
        saved = model.update(*sample(2, shift=2.))
        frozen = {k: v.boxes.copy() for k, v in saved.items()}
        for t in range(3, 10):
            out = model.update(*sample(t, ()))
            self.assertEqual(set(out), set(METHODS))
            for key, horizon in (("locked", 3), ("disputed", 6)):
                pred = out[key].predictions
                self.assertEqual(len(pred), int(t - 2 <= horizon))
                self.assertFalse(len(out[key + "_observed"].predictions))
                if len(pred):
                    self.assertEqual(pred[0, 0], 7)
                    self.assertAlmostEqual((pred[0, 1] + pred[0, 3]) / 2, 115 + 2 * (t - 1))
        model.update(*sample(10, shift=45.))
        for k in METHODS:
            np.testing.assert_array_equal(saved[k].boxes, frozen[k])

    def test_predictions_stop_on_overlap_or_withheld_report(self):
        for blocked in ("overlap", "withheld"):
            model = Forecast(np.array([960, 540]), 30, dense=False, compensate=False)
            for t in (1, 2):
                r, p, _, _ = sample(t)
                model.update(r, p, [t == 1 or blocked != "withheld"])
            ids = (8,) if blocked == "overlap" else ()
            r, p, _, _ = sample(3, ids)
            self.assertFalse(len(model.update(r, p, [True] * len(r))))
            r, p, _, _ = sample(4, ())
            self.assertFalse(len(model.update(r, p, [])))

    def test_peer_translation_uses_current_frame(self):
        model = live()
        for t in (1, 2):
            model.update(*sample(t, (1, 2, 3, 4)))
        result = model.update(*sample(3, (1, 2, 3), shift=8.))
        pred = result["disputed"].predictions
        self.assertEqual(pred.shape, (1, 5))
        self.assertEqual(pred[0, 0], 4)
        self.assertAlmostEqual((pred[0, 1] + pred[0, 3]) / 2, 573.)

    def test_invalid_sequence_and_duplicate_ids(self):
        with self.assertRaises(ValueError):
            live().update(*sample(2))
        with self.assertRaises(ValueError):
            live().update(*sample(1, (7, 7)))

    def test_strict_gate_does_not_trade_people(self):
        baseline = dict(cohort=1, restored_triplets=1, lost=0, changed_id=0,
                        new_isolated=0, people_worse_IDSW=0, people_worse_Frag=0)
        self.assertEqual(preservation(baseline), [])
        for k, v in baseline.items():
            self.assertTrue(preservation({**baseline, k: 1 - v, "gained": 100}))


if __name__ == "__main__":
    unittest.main()
