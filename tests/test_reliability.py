"""Tests for paired guards, prompt ancestry, exact replay and the original baseline."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from audit import audit
from reliability.feedback import policy_nodes
from reliability.gate import RULE, fingerprint, paired_decision
from reliability.search import search
from rsi.config import load_config, read_json
from rsi.data import make_synthetic
from rsi.metrics import msa_metrics, objective
from rsi.sandbox import protected_hashes
from scripts.replay import replay

LABELS = [-0.5, 0.5, -2.0, 2.0] * 4


def example(pred):
    scores = [objective(msa_metrics(p, LABELS)) for p in pred]
    seeds = list(range(len(pred)))
    return dict(
        source_sha256="fixture",
        objective="acc2_f1",
        loaded_splits=["train", "valid"],
        valid_labels=LABELS,
        valid_groups=np.repeat(np.arange(4), 4).tolist(),
        seeds=seeds,
        scores=scores,
        per_seed=[dict(seed=i, valid_pred=p) for i, p in enumerate(pred)],
        valid_mean=dict(mae=0.7),
    )


def assess(parent, child, extra=None):
    return paired_decision(
        parent,
        child,
        {fingerprint(parent): 0} | (extra or {}),
        load_config()["loop"],
        RULE,
    )


def wrong(*indices):
    return [-y if i in indices else y for i, y in enumerate(LABELS)]


class PairedTests(unittest.TestCase):
    def setUp(self):
        self.left = example([wrong(0, 1, 2, 6, 10, 14)] * 12)
        self.right = example([LABELS] * 12)

    def test_accept_and_duplicate_non_parent(self):
        self.assertEqual(assess(self.left, self.right)["status"], "accepted")
        result = assess(self.left, self.right, {fingerprint(self.right): 7})
        info = result["feedback"]
        self.assertEqual(result["status"], "rejected")
        self.assertEqual(info["duplicate_of"], 7)
        self.assertEqual(info["blocked"], ["duplicate"])
        self.assertEqual(info["policy_signal"], -1)
        self.assertGreater(result["delta"], 0)
        result["changes"] = {"config": {}, "definitions": ["forward"]}
        self.assertEqual(policy_nodes([result])[0]["delta"], -1)
        self.assertGreater(result["delta"], 0)
        self.assertEqual(assess(self.left, self.left)["feedback"]["duplicate_of"], 0)

    def test_weak_regression_veto_even_when_both_blocks_improve(self):
        trial = example([wrong(0, 1, 4)] * 12)
        result = assess(self.left, trial)
        self.assertGreater(result["delta"], result["threshold"])
        self.assertEqual(result["feedback"]["weak"]["net"], -12)
        self.assertEqual(result["feedback"]["blocked"], ["weak"])

    def test_confirmation_and_video_stability(self):
        trial = example([LABELS] * 3 + [wrong(0, 1, 2, 6, 10, 14)] * 9)
        r = assess(self.left, trial)
        self.assertEqual(r["feedback"]["confirm_gain"], 0)
        self.assertIn("confirmation", r["feedback"]["blocked"])
        only_one = assess(example([wrong(0)] * 12), self.right)
        self.assertEqual(only_one["feedback"]["blocked"], ["video"])

    def test_mae_and_alignment(self):
        self.right["valid_mean"]["mae"] = 0.8
        self.assertEqual(assess(self.left, self.right)["feedback"]["blocked"], ["mae"])
        for name, value in (
            ("valid_groups", [1] * 16),
            ("source_sha256", "other"),
            ("seeds", list(range(1, 13))),
            ("loaded_splits", ["train", "valid", "test"]),
        ):
            with self.assertRaises(ValueError):
                assess(self.left, self.right | {name: value})

    def test_one_se_uses_paired_differences(self):
        a = example([wrong(0, 1, 2, 6, 10, 14), wrong(2, 6, 10)] * 6)
        b = example([wrong(0, 1), wrong(2, 6, 10)] * 6)
        actual = assess(a, b)
        exp_se = np.std(np.subtract(b["scores"], a["scores"]), ddof=1) / np.sqrt(12)
        self.assertAlmostEqual(actual["se"], exp_se)

    def test_altered_rules_refused(self):
        cfg = load_config()
        cfg.update(reliability=RULE | {"min_weak_net": -1})
        with self.assertRaises(ValueError):
            search(cfg, Path("unreachable"))


class RoundTripTest(unittest.TestCase):
    def test_real_workers_meta_audit_and_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "tiny.pkl"
            make_synthetic(path, small=True)
            cfg = load_config(
                overrides=[
                    f"data.path={path}",
                    "llm.provider=mock",
                    "eval.device=cpu",
                    "eval.seeds=[0,1,2,3]",
                    "eval.max_epochs=1",
                    "loop.iterations=2",
                    "meta.every=1",
                ]
            )
            cfg["reliability"] = RULE.copy()
            run = root / "robust"
            # An interruption after the durable first trial must not duplicate it.
            from reliability import search as controller

            actual = controller.try_proposal

            def stop(*args):
                if args[3] == 2:
                    raise InterruptedError()
                return actual(*args)

            with patch.object(controller, "try_proposal", side_effect=stop):
                with self.assertRaises(InterruptedError):
                    search(cfg, run)
            search(cfg, run, resume=True)
            checked = audit(run, with_data=True)
            self.assertEqual(checked["versions"], 2)
            meta = read_json(run / "strategies/v1_meta_exchange.json")
            self.assertIn("Actual dS=", meta["prompt"])
            ex = read_json(run / "nodes/0002/exchanges.json")
            self.assertIn("MEASURED PARENT STATE", ex[0]["prompt"])
            self.assertEqual(read_json(run / "protected_hashes.json"), protected_hashes())
            replay(run, root / "offline")
            check = read_json(root / "offline/replay_check.json")
            self.assertEqual(check["max_abs_prediction_delta"], 0)
            self.assertEqual(check["proposals"], 2)
