import unittest

import numpy as np

from proposals.probe import paired
from proposals.quality import check_gates
from proposals.results import compare
from proposals.study import ARMS, BRIDGE, FINAL, PRIMARY, SEEDS, setup
from rsi.metrics import msa_metrics, objective
from tests.test_reliability import LABELS, example, wrong


class Checks(unittest.TestCase):
    def test_threshold_and_shadow_reasons(self):
        parent = example([wrong(0, 1, 6, 10)] * 12)
        child = example([LABELS] * 12)
        # Control the paired score vectors to exercise the two numerical boundaries.
        parent["scores"] = [80] * 12
        child["scores"] = [80.25] * 12
        strict, loose = check_gates(parent, child, {}, setup("v2", 1)["loop"])
        self.assertEqual(strict["feedback"]["blocked"], ["gain"])
        self.assertEqual(loose["status"], "accepted")
        child["scores"] = [80.15] * 12
        _, loose = check_gates(parent, child, {}, setup("v2", 1)["loop"])
        self.assertEqual(loose["feedback"]["blocked"], ["gain"])

    def test_independent_seeds_and_control_labels(self):
        y = np.array([0.0, -1.0, 0.5, 1.0, -0.3, 2.0, -1.0, -2.0, 0.1])
        groups = np.repeat(np.arange(3), 3)

        def record(which):
            pred = np.stack([y if s in which else -y for s in FINAL])
            v = np.array([objective(msa_metrics(p, y)) for p in pred])
            return dict(pred=pred, valid=v, scores=v, code="fixture")

        selected = {k: [record(BRIDGE) for _ in SEEDS] for k in ("root", "frozen", *ARMS)}
        selected["v3"] = [record(PRIMARY) for _ in SEEDS]
        positive = compare(selected, y, groups, PRIMARY, True, reps=90)
        self.assertTrue(positive["stable_vs_root_and_rerun"])
        self.assertTrue(positive["stable_vs_frozen"])
        self.assertEqual(positive["scores"]["v3"]["predictions"], 1)
        neg = compare(selected, y, groups, BRIDGE, False, reps=90)
        self.assertEqual(neg["contrasts"]["v3-root"]["delta"], -100)
        self.assertNotIn("stable_vs_root_and_rerun", neg)
        selected["v3"] = selected["v3"][:3] + selected["v2"][:3]
        partial = compare(selected, y, groups, PRIMARY, True, reps=90)
        self.assertEqual(partial["contrasts"]["v3-v2"]["search_wins"], 3)
        self.assertFalse(partial["stable_vs_root_and_rerun"])

    def test_invalid_probe_is_never_counted_as_a_loss(self):
        rows = [
            dict(
                search=0,
                trial=1,
                condition=kind,
                op=op,
                original="original",
                score=s,
                status=status,
            )
            for kind, op, s, status in [
                ("ordered", "original", 80.0, "ok"),
                ("shuffled", "other", 81.0, "ok"),
                ("blind", None, None, "invalid"),
            ]
        ]
        out = paired(rows)
        self.assertEqual(out["ordered-shuffled"]["losses"], 1)
        self.assertEqual(out["shuffled-blind"]["valid"], 0)
        self.assertIsNone(out["shuffled-blind"]["mean"])
        self.assertEqual(out["ordered_matches"]["same_edit"], 1)
