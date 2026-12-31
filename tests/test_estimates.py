"""Check the two resampling schemes against direct resampling of raw examples."""

import unittest

import numpy as np

from reliability.analyze import compare, tables
from reliability.estimates import bootstrap, contrast, counts, stability, transitions
from reliability.extension import memory_scores
from reliability.memory import config
from reliability.probe import SEEDS, choose
from reliability.study import ARMS, BRIDGE, DEFAULT_ROOT, FINAL, PRIMARY, configuration, roster
from rsi.metrics import msa_metrics, objective


class EstimationTests(unittest.TestCase):
    def test_rejected_candidate_selection_never_uses_test_scores(self):
        empty = [{"id": 0, "status": "accepted"}]
        self.assertIsNone(choose(empty))
        rows = [
            {"id": i, "status": status, "delta": value, "feedback": {"duplicate_of": duplicate}}
            for i, (status, value, duplicate) in enumerate(
                [
                    ("rejected", 12.0, 0),
                    ("accepted", 1.0, None),
                    ("invalid", None, None),
                    ("rejected", -0.75, None),
                    ("rejected", -0.3, None),
                    ("rejected", -0.3, None),
                ],
                1,
            )
        ]
        self.assertEqual(choose(empty + rows)["id"], 5)

    def test_balanced_roster_and_unseen_training_seeds(self):
        jobs = roster(DEFAULT_ROOT)
        self.assertEqual(len(jobs), 18)
        self.assertEqual(len({p for _, _, p in jobs}), len(jobs))
        self.assertFalse(set(SEEDS) & set(FINAL))
        self.assertEqual(len(FINAL), len(set(FINAL)))
        for arm, seed, _ in jobs:
            cfg = configuration(arm, seed, 18081)
            self.assertFalse(set(cfg["eval"]["seeds"]) & set(SEEDS + FINAL))
            self.assertEqual(cfg["loop"]["iterations"], 30)
            self.assertEqual(len(cfg["eval"]["seeds"]), 3 if arm == "legacy" else 12)
            self.assertEqual("reliability" in cfg, arm == "robust")
            followup = config(seed, 18081)
            self.assertEqual(len(followup["eval"]["seeds"]), 32)
            self.assertFalse(set(followup["eval"]["seeds"]) & set(SEEDS + FINAL))
            if arm == "robust":
                self.assertEqual(followup["reliability"], cfg["reliability"])

    def setUp(self):
        self.y = np.array([0, 2.0, -0.2, 2.0, -1.0, 0.3, -0.8, 1.0])
        self.groups = np.array([0, 0, 0, 1, 1, 1, 2, 2])
        rng = np.random.default_rng(10)
        self.left, self.right = rng.normal(size=(2, 2, 3, len(self.y)))
        self.a = counts(self.y, self.left, self.groups)
        self.b = counts(self.y, self.right, self.groups)

    def test_raw_resampling(self):
        reps = 12
        result = bootstrap(self.a, self.b, reps=reps, seed=7)
        rng = np.random.default_rng(7)

        def picks(n):
            return [np.repeat(np.arange(n), w) for w in rng.multinomial(n, [1 / n] * n, reps)]

        cross, video = [], []
        for g, s, t in zip(picks(3), picks(2), picks(3), strict=True):
            clip = np.concatenate([np.where(self.groups == v)[0] for v in g])
            delta = np.empty((2, 3))
            for i, j in np.ndindex(delta.shape):
                x = objective(msa_metrics(self.left[i, j, clip], self.y[clip]))
                y = objective(msa_metrics(self.right[i, j, clip], self.y[clip]))
                delta[i, j] = y - x
            video.append(delta.mean())
            cross.append(delta[np.ix_(s, t)].mean())
        for key, expected in (("crossed", cross), ("video_only", video)):
            np.testing.assert_allclose(result[key], np.quantile(expected, [0.025, 0.975]))

    def test_tie_and_direction(self):
        zero = contrast(self.y, self.left, self.left, self.a, self.a, False, reps=300)
        self.assertEqual(zero["crossed"], [0, 0])
        self.assertEqual(zero["training_wins"], 0)
        self.assertEqual(zero["flips"]["all"]["fixed"], 0)
        forward = contrast(self.y, self.left, self.right, self.a, self.b, False, reps=300)
        backward = contrast(self.y, self.right, self.left, self.b, self.a, False, reps=300)
        self.assertAlmostEqual(forward["delta"], -backward["delta"])
        np.testing.assert_allclose(forward["crossed"], -np.asarray(backward["crossed"])[::-1])

    def test_separate_stability_and_bridge(self):
        # A deliberately opposite outcome on the two lists of seeds. Pooling is detectable.
        def record(predict):
            return dict(
                pred=predict,
                valid=np.ones(len(FINAL)),
                scores=np.array([objective(msa_metrics(x, self.y)) for x in predict]),
            )

        bad = record(np.tile(-self.y, (len(FINAL), 1)))
        good = record(np.stack([self.y if i in PRIMARY else -self.y for i in FINAL]))
        arms = {
            "root": [bad] * 6,
            "legacy": [bad] * 6,
            "robust": [good] * 6,
            "more": [bad] * 6,
            "archived": [bad] * 3,
        }
        main = compare(arms, self.y, self.groups, PRIMARY, True)
        old = compare(arms, self.y, self.groups, BRIDGE, False)
        self.assertTrue(main["stable_improvement"])
        self.assertAlmostEqual(main["contrasts"]["robust-legacy"]["delta"], 100)
        self.assertEqual(old["contrasts"]["robust-legacy"]["delta"], 0)
        self.assertNotIn("stable_improvement", old)
        self.assertEqual(len(main["contrasts"]["robust-archived"]["by_search"]), 3)
        example = {arm: {"decisions": {}, "endpoint_not_root": 0} for arm in ARMS}
        self.assertIn("robust-legacy", tables(main, old, example))
        arms.pop("archived")
        arms["memory"] = [good] * 6
        followup = memory_scores(arms, self.y, self.groups, PRIMARY, True)
        self.assertEqual(followup["distinct_predictions"], 1)
        self.assertEqual(followup["contrasts"]["robust"]["delta"], 0)
        self.assertEqual(followup["contrasts"]["legacy"]["delta"], 100)

    def test_masks_and_crossed_thresholds(self):
        labels = np.array([0.0, -1.0, 0.1, 0.2, -0.4, 2.0])
        predicted = labels[None, None, :]
        measures = transitions(labels, predicted, -predicted)
        self.assertEqual(measures["weak"]["broken"], 3)
        self.assertEqual(measures["all"]["net"], -5)
        searches = [1] * 4 + [0, -1]
        seeds = [1] * 14 + [0] * 6
        self.assertTrue(stability(searches, seeds, 0.01)["stable"])
        self.assertFalse(stability(searches, seeds, 0.0)["stable"])
        self.assertFalse(stability([0] * 6, seeds, 1)["stable"])
        self.assertFalse(stability(searches, [1] * 13 + [0] * 7, 1)["stable"])
        with self.assertRaises(ValueError):
            stability(searches, seeds[:5], 1)
