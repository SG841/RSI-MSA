"""Tests for the bounded proposer, separate gates, and recovered paired decisions."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from audit import audit
from proposals.driver import search, validate_conditions
from proposals.library import (
    ACTIONS,
    BASELINE,
    INITIAL,
    PILOT_ACTIONS,
    TEMPLATE,
    change,
    compile_recipe,
    menu,
    settings,
    signature,
)
from proposals.pilot import folds
from proposals.policy import decode
from proposals.study import ARMS, BRIDGE, PRIMARY, TRAIN, setup
from reliability.gate import paired_decision
from reliability.study import configuration
from rsi.config import read_json
from rsi.data import make_synthetic
from rsi.llm_client import ChatClient
from rsi.sandbox import load_recipe, static_check
from scripts.replay import replay
from tests.test_reliability import LABELS, example, wrong


class TypedEdits(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def test_catalog(self):
        self.assertEqual(len(PILOT_ACTIONS), 51)
        self.assertEqual(menu(INITIAL, []), PILOT_ACTIONS)
        for op in PILOT_ACTIONS:
            child = change(INITIAL, op)
            code = compile_recipe(child)
            self.assertTrue(static_check(code)[0], op)
            self.assertEqual(settings(code), child)
            self.assertEqual(sum(INITIAL[k] != v for k, v in child.items()), 1)
            self.assertNotIn(op, menu(INITIAL, [{"state_id": signature(child)}]))
            self.assertTrue(all(change(child, x) != INITIAL for x in menu(child, [])))
        with self.assertRaises(ValueError):
            compile_recipe(INITIAL | {"text_pool": "custom"})
        for malformed in (
            "{}",
            '{"edit":"E01","hypothesis":"unchanged"}',
            '{"edit":"E02","hypothesis":"valid","code":"invalid"}',
        ):
            self.assertTrue(decode(INITIAL, PILOT_ACTIONS, malformed).parse_error)

    @staticmethod
    def outputs(code):
        torch.manual_seed(43)
        r = load_recipe(code)
        dims = {"text": 24, "audio": 5, "vision": 20, "seq_len": 8}
        net = r.build_model(dims, r.CONFIG)
        args = [torch.randn(5, 8, dims[k]) for k in ("text", "audio", "vision")]
        mask = torch.ones(5, 8)
        mask[0, 1:] = 0
        mask[2, 3:] = 0
        y = torch.tensor([0.0, -0.5, -2.0, 1.0, 0.2])
        out = net(*args, mask)
        loss = r.compute_loss(out, y, r.CONFIG, 1)
        loss.backward()
        opt = r.build_optimizer(net, r.CONFIG)
        sched = r.build_scheduler(opt, r.CONFIG, 2, 3) if hasattr(r, "build_scheduler") else None
        opt.step()
        if sched is not None:
            sched.step()
        net.eval()
        z = net(*args, mask)["pred"]
        modified = [x + 12345 * (1 - mask).unsqueeze(-1) for x in args]
        torch.testing.assert_close(z, net(*modified, mask)["pred"], rtol=0, atol=0)
        return out["pred"].detach(), z.detach(), loss.detach()

    def test_baseline_semantics(self):
        script = TEMPLATE.replace("CONFIG = {}", f"CONFIG = {INITIAL!r}")
        for a, b in zip(self.outputs(BASELINE), self.outputs(script), strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)

    def test_all_actions_and_combinations(self):
        parent = INITIAL
        for op in PILOT_ACTIONS:
            state = change(INITIAL, op)
            key, value = ACTIONS[op]
            parent = parent | {key: value}
            for candidate in (state, parent):
                preds, z, loss = self.outputs(compile_recipe(candidate))
                self.assertEqual(tuple(preds.shape), (5,))
                self.assertTrue(torch.isfinite(z).all() and torch.isfinite(loss))

    def test_group_split(self):
        fs = folds(range(52))
        self.assertEqual(sorted(i for f in fs for i in f["assess"]), list(range(52)))
        for f in fs:
            self.assertEqual([len(f[k]) for k in ("fit", "stop", "assess")], [33, 6, 13])
            self.assertEqual(len(set(sum(f.values(), []))), 52)

    def test_same_budget_relaxed_threshold(self):
        for arm in ARMS:
            c = setup(arm, 2)
            self.assertEqual(c["eval"]["seeds"], TRAIN)
            self.assertFalse(set(TRAIN) & set(PRIMARY + BRIDGE))
            if arm != "v2":
                validate_conditions(c)
            else:
                original = configuration("robust", 2, 18081)
                original["eval"]["seeds"] = TRAIN
                original["exp_name"] = "v2_s2"
                self.assertEqual(c, original)
        before = example([wrong(2, 6, 10, 14)] * 12)

        def apply(n, arm):
            cfg = setup(arm, 0)
            after = example([wrong(0)] * n + [LABELS] * (12 - n))
            return paired_decision(before, after, {}, cfg["loop"], cfg["reliability"])["status"]

        self.assertEqual(apply(3, "edit"), "rejected")
        self.assertEqual(apply(3, "v3"), "accepted")
        self.assertEqual(apply(4, "v3"), "rejected")


class FakeChoice(ChatClient):
    def _mock(self, kind, prompt):
        if kind == "meta":
            return super()._mock(kind, prompt)
        if kind == "propose" and self.counter[kind] == 1:
            return "not structured"
        op = "E15" if kind == "repair" else "E55"
        return '{"edit":"' + op + '","hypothesis":"Test a change against the parent."}'


class Integration(unittest.TestCase):
    def test_repair_meta_resume_replay(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "tiny.pkl"
            make_synthetic(path, small=True)
            for arm in ("v3", "uniform", "gate"):
                cfg = setup(arm, 0)
                cfg["data"]["path"] = str(path)
                cfg["llm"]["provider"] = "mock"
                cfg["loop"]["iterations"] = 2
                cfg["meta"]["every"] = 1
                cfg["eval"].update(seeds=[0, 1, 2, 3], max_epochs=1)
                run = path.parent / arm
                if arm == "v3":
                    search(cfg, run, client_factory=FakeChoice)
                elif arm == "uniform":
                    from proposals.driver import try_proposal

                    def stop(*args):
                        if args[3] == 2:
                            raise InterruptedError()
                        return try_proposal(*args)

                    with (
                        patch("proposals.driver.try_proposal", side_effect=stop),
                        self.assertRaises(InterruptedError),
                    ):
                        search(cfg, run)
                    search(cfg, run, resume=True)
                else:
                    search(cfg, run)
                record = audit(run)
                self.assertEqual(record["versions"], 1 if arm == "uniform" else 2)
                if arm == "v3":
                    self.assertEqual(record["messages"], 4)
                    self.assertEqual(read_json(run / "nodes/0001/node.json")["op"], "E15")
                    msg = read_json(run / "nodes/0002/exchanges.json")[0]["prompt"]
                    self.assertIn("E15", msg.split("## AVAILABLE SINGLE EDITS")[0])
                dst = path.parent / f"replica_{arm}"
                replay(run, dst)
                self.assertEqual(
                    read_json(dst / "replay_check.json")["max_abs_prediction_delta"], 0
                )
