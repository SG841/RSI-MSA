import json
import math
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from rsi.archive import Archive, decision
from rsi.config import ROOT, load_config, read_json
from rsi.improver import LLMImprover, RandomImprover
from rsi.llm_client import ChatClient, clean_response
from rsi.meta import StrategyManager
from rsi.prompts import build_meta_prompt, format_feedback, parse_response, parse_strategy
from rsi.recipe_utils import get_config, replace_config

BASE = (ROOT / "recipes/baseline.py").read_text()
CFG = load_config(overrides=["llm.provider=mock"])


def attempt(i, delta, status="accepted"):
    return {
        "id": i,
        "parent_id": 0,
        "parent_score": 83,
        "category": "fusion",
        "status": status,
        "delta": delta,
        "n_repairs": 0,
        "score": 83 + delta,
        "acc2_gap": 0.1,
        "change_summary": "test",
    }


class FeedbackTests(unittest.TestCase):
    def test_assembler(self):
        meta = {"category": "fusion", "hypothesis": "X", "change_summary": "Y"}
        reply = (
            "```json\n{}\n```\n```python\nx\n```\n```json\n"
            + json.dumps(meta)
            + "\n```\n```python\nx = 12\n```"
        )
        self.assertEqual(parse_response(reply), (meta, "x = 12\n", None))
        self.assertIn("parse_error", parse_response("No code")[2])
        self.assertIsNone(parse_strategy("```markdown\n" + ("x " * 351) + "\n```"))
        self.assertEqual(clean_response("<think>foo\nbar</think> answer"), "answer")

    def test_score_only_hides_diagnostics(self):
        ev = dict(
            objective="corr",
            score_mean=1.0,
            score_std=0.5,
            scores=[0.5, 1.5],
            valid_mean={"mae": 2},
            valid_std={},
            diagnostics={"secret": "UNIQUE"},
            n_params=20,
        )
        self.assertEqual(
            set(json.loads(format_feedback(ev, "score_only"))),
            {"objective", "score_mean", "score_std", "scores"},
        )
        self.assertIn("UNIQUE", format_feedback(ev, "full"))
        basic = {"text": "initial", "version": 0}
        for mode, visible in (("full", True), ("score_only", False)):
            prompt = build_meta_prompt(basic, [], "retain", [attempt(1, 1)], [attempt(1, 1)], mode)
            self.assertEqual("acc2_gap" in prompt, visible)

    def test_first_error_round_trip(self):
        client = ChatClient(CFG["llm"], CFG["search_space"])
        model = LLMImprover(client, "score_only", 1000000)
        ev = dict(objective="corr", score_mean=1, score_std=0, scores=[1])
        prop = model.propose({"id": 0}, BASE, ev, [], [], "v0")
        self.assertIn("mock bug", prop.code)
        good = model.repair(prop, "RuntimeError: mock bug")
        self.assertFalse(good.parse_error)
        self.assertNotIn("mock bug", good.code)
        self.assertEqual(get_config(prop.code), get_config(good.code))
        self.assertEqual([x["kind"] for x in good.exchanges], ["propose", "repair"])

    def test_config_rewrite_preserves_source(self):
        code = "CONFIG = {'中文': 1, 'width': 11} # keep\n"
        changed = replace_config(code, {"width": 7})
        self.assertEqual(changed, code.replace("11", "7"))
        random_op = RandomImprover(CFG["search_space"], 5)
        proposed = random_op.propose({"id": 0}, BASE)
        self.assertEqual(
            set(json.loads(proposed.metadata["change_summary"])), set(CFG["search_space"])
        )
        self.assertIsNone(random_op.repair(proposed, ""))
        with self.assertRaises(ValueError):
            random_op.propose({"id": 9}, BASE)

    def test_policy_fallback_and_rollback(self):
        cfg = CFG["meta"] | {"every": 2}
        client = ChatClient(CFG["llm"], CFG["search_space"])
        with tempfile.TemporaryDirectory() as d:
            m = StrategyManager(cfg, client, "initial", Path(d))
            rows = [attempt(1, 0.9), attempt(2, 0.9)]
            m.maybe_update(3, rows)
            self.assertEqual(m.version, 1)
            self.assertIn("Window 1", m.text)
            rows += [attempt(3, -2, "rejected"), attempt(4, -2, "rejected")]
            with patch.object(client, "_mock", return_value="not markdown"):
                update = m.maybe_update(5, rows)
            self.assertTrue(update["reverted"])
            self.assertFalse(update["parse_ok"])
            self.assertEqual(m.version, 2)
            self.assertEqual(m.text, "initial\n")
            ex = read_json(Path(d) / "v2_meta_exchange.json")
            self.assertIn("below decayed incumbent", ex["prompt"])
            self.assertTrue(ex["prompt"].endswith("initial\n"))
            self.assertIsNone(m.maybe_update(5, rows))


class ArchiveTests(unittest.TestCase):
    def test_no_rejected_parent_and_all_child_counts(self):
        with tempfile.TemporaryDirectory() as d:
            a = Archive(d)
            a.nodes = [
                {"id": 0, "status": "accepted", "score": 83, "parent_id": None},
                {"id": 1, "status": "accepted", "score": 84, "parent_id": 0},
                {"id": 2, "status": "rejected", "score": 85, "parent_id": 0},
                {"id": 3, "status": "invalid", "score": None, "parent_id": 0},
            ]
            w = a.weights(1)
            self.assertEqual(set(w), {0, 1})
            self.assertAlmostEqual(w[0], math.exp(-1) / 4)
            self.assertEqual(w[1], 1)
            self.assertEqual(a.best()["id"], 1)
            rng = random.Random(81)
            self.assertEqual({a.select_parent(rng)["id"] for _ in range(1000)}, {0, 1})

    def test_strict_acceptance(self):
        p = {"score": 80, "score_std": 0.5}
        ev = {"status": "ok", "seeds": [0, 1], "score_mean": 80.5, "score_std": 0.5}
        self.assertEqual(decision(p, ev, CFG["loop"])["status"], "rejected")
        self.assertEqual(decision(p, ev | {"score_mean": 80.51}, CFG["loop"])["status"], "accepted")
        self.assertEqual(decision(p, {"status": "error"}, CFG["loop"])["status"], "invalid")


if __name__ == "__main__":
    unittest.main()
