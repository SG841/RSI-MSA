"""Delete a group at a time, checking F1 by scoring the remaining clips explicitly."""

import unittest

import numpy as np
from sklearn.metrics import accuracy_score, f1_score

from proposals.influence import deleted, difference, profile


class InfluenceTests(unittest.TestCase):
    def setUp(self):
        self.y = np.array([0, -1, 0.1, 0.4, -0.3, -0.1, 1, -1, 2])
        self.groups = np.array([3, 5, 5, 5, 3, 1, 1, 1, 1])

    def test_removal_recomputes_pooled_f1_without_neutrals(self):
        a = np.random.default_rng(27).normal(size=(3, 2, self.y.size))
        b = profile(self.y, self.groups, a)
        for k, g in enumerate(np.unique(self.groups)):
            use = (self.y != 0) & (self.groups != g)
            truth = self.y[use] > 0
            scores = [
                50 * (accuracy_score(truth, p) + f1_score(truth, p, average="weighted"))
                for p in a[:, :, use].reshape(6, -1) > 0
            ]
            self.assertAlmostEqual(b["drop_video"][k], np.mean(scores))

    def test_unchanged_searches_count_as_ties_and_remain_in_primary_mean(self):
        a = np.stack([[self.y, self.y], [self.y, self.y], [-self.y, self.y]])
        b = np.stack([[self.y, -self.y]] * 3)
        left = profile(self.y, self.groups, a)
        d = difference(left, profile(self.y, self.groups, b))
        self.assertEqual(left["distinct"], 2)
        self.assertEqual([d[k] for k in ("wins", "ties", "losses")], [3, 2, 1])
        self.assertAlmostEqual(d["delta"], 100 / 3)
        self.assertAlmostEqual(d["equal_distinct_delta"], 25)
        np.testing.assert_allclose(d["drop_search"], [25, 25, 50])
        np.testing.assert_allclose(d["drop_train"], [100, -100 / 3])

    def test_empty_deletions_rejected(self):
        with self.assertRaises(ValueError):
            deleted(np.array([1.0]))
        with self.assertRaises(ValueError):
            profile(self.y, np.zeros_like(self.groups), self.y.reshape(1, 1, -1))
