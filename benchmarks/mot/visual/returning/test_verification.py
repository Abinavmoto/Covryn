"""Causal admission after low-confidence observations, missed frames and ID changes."""

import unittest

import numpy as np

from .verification import Verification


class VerificationTest(unittest.TestCase):
    def setUp(self):
        self.policy = Verification(640, 480, 20)

    def step(self, *ids, confidence=.80, risk=.1, support=False):
        rows = np.zeros((len(ids), 13))
        rows[:, 1] = ids
        rows[:, 7] = confidence
        zoom = np.full((len(ids), 5), np.nan)
        other = np.full((len(ids), 4), np.nan)
        if support:
            zoom[:, 0] = .5
            other[:, 3] = .5
        return self.policy.update(rows, np.full(len(ids), risk), zoom, other).tolist()

    def test_vote_accelerates_only_the_same_id(self):
        self.assertEqual(self.step(1, support=True), [False])
        self.assertEqual(self.step(2, 1, support=True), [False, True])
        self.assertEqual(self.step(1, 2), [True, False])

    def test_weak_scores_and_empty_frames_reset(self):
        for _ in range(2):
            self.assertEqual(self.step(1), [False])
        self.assertEqual(self.step(1), [True])
        self.assertEqual(self.step(1, confidence=.5), [False])
        self.assertEqual(self.step(1, support=True), [False])
        self.assertEqual(self.step(), [])
        self.assertEqual(self.step(1, support=True), [False])

    def test_abstentions_do_not_override_risk(self):
        for _ in range(3):
            self.assertEqual(self.step(1, risk=.4), [False])
        self.assertEqual(self.step(1, risk=.4, support=True), [False])
        self.assertEqual(self.step(1, risk=.4, support=True), [True])

    def test_two_votes_still_require_strong_score_for_early_release(self):
        self.assertEqual(self.step(1, support=True), [False])
        self.assertEqual(self.step(1, confidence=.7, support=True), [False])
        self.assertEqual(self.step(1, confidence=.7, support=True), [True])
