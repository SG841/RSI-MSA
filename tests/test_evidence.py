"""Cross-check experiment design and independent audit failure paths."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from analysis.components import effects
from analysis.seed_sensitivity import nearest
from loop import try_proposal
from rsi.archive import Archive
from rsi.config import ROOT, load_config, read_json
from rsi.improver import Proposal
from rsi.llm_client import ChatClient
from rsi.meta import assess
from scripts.evidence import restore
from scripts.study import plan


class EvidenceTests(unittest.TestCase):
    def test_balanced_component_effects(self):
        # Synthetic score = 2D - L + 3S + 4DL plus a common per-seed shift.
        values = {}
        for i in range(8):
            key = f"{i:03b}"
            d, loss, s = map(int, key)
            y = 2 * d - loss + 3 * s + 4 * d * loss
            values[key] = [y + 0.1, y - 0.1, y]
        out = effects(values)
        self.assertAlmostEqual(out["D"]["marginal"]["mean"], 4)
        self.assertAlmostEqual(out["L"]["marginal"]["mean"], 1)
        self.assertAlmostEqual(out["S"]["marginal"]["mean"], 3)
        self.assertAlmostEqual(out["D"]["with_other_two_on"]["mean"], 6)
        self.assertAlmostEqual(out["joint"]["mean"], 8)

    def test_matched_design(self):
        jobs = list(plan(load_config(), [0, 1, 2]))
        self.assertEqual(len(jobs), 12)
        self.assertEqual(len({job[2] for job in jobs}), 12)
        for _, cfg, _ in jobs:
            self.assertEqual(cfg["eval"], jobs[0][1]["eval"])
            self.assertEqual(cfg["loop"], jobs[0][1]["loop"])
            self.assertEqual(cfg["llm"], jobs[0][1]["llm"])
        self.assertEqual(jobs[1][1]["improver"]["feedback"], "score_only")
        self.assertFalse(jobs[2][1]["meta"]["enabled"])
        self.assertEqual(jobs[3][1]["improver"]["type"], "random")

    def test_role_rng_independence(self):
        cfg = load_config(overrides=["llm.provider=mock"])
        transcripts = []
        for with_meta in (False, True):
            client = ChatClient(cfg["llm"], cfg["search_space"], 11)
            with patch.object(client, "_mock", return_value="fixture"):
                client.chat("", "## TASK: PROPOSE")
                if with_meta:
                    client.chat("", "## TASK: META")
                    client.chat("", "## TASK: REPAIR")
                client.chat("", "## TASK: PROPOSE")
                transcripts.append(client.last["seed"])
        self.assertEqual(transcripts, [11 * 1000003 + 3] * 2)

    def test_static_failure_does_not_spawn_worker(self):
        code = (ROOT / "recipes/baseline.py").read_text()
        prop = Proposal(
            code + "\nimport os\n",
            {"category": "other", "hypothesis": "blocked", "change_summary": "bad"},
        )
        cfg = load_config(overrides=["loop.max_repairs=0"])
        parent = {"id": 0, "score": 80, "score_std": 1}
        with (
            tempfile.TemporaryDirectory() as d,
            patch("loop.evaluate", side_effect=AssertionError("untrusted call")),
        ):
            a = Archive(d)
            n = try_proposal(cfg, None, a, 1, parent, code, prop, SimpleNamespace(version=0))
            self.assertEqual(n["status"], "invalid")
            self.assertEqual(n["attempt_errors"], ["StaticViolation"])
            self.assertIn("Forbidden import", n["static_violations"][0])
            self.assertEqual(read_json(a.folder(1) / "eval.json")["error_type"], "StaticViolation")

    def test_blocked_policy_cannot_regain_incumbency(self):
        c = load_config()["meta"]
        good = {"status": "accepted", "delta": 2, "parent_score": 90}
        fault = {"status": "invalid"}
        poor = {"status": "rejected", "delta": -1, "parent_score": 80}
        a, _, _, _, _ = assess([], 0, None, [poor] * 5, c)
        b, _, _, _, _ = assess([a], 1, 0, [good] * 2 + [fault] * 3, c)
        _, table, inc, _, _ = assess([a, b], 2, 0, [poor] * 5, c)
        self.assertGreater(table[1]["decayed_score"], table[2]["decayed_score"])
        self.assertTrue(table[1]["hard_reverted"])
        self.assertEqual(inc, 2)

    def test_closest_edge_is_stable(self):
        candidate = {"id": 2, "status": "rejected", "delta": 0.4, "threshold": 0.5}
        rows = [
            {},
            {"id": 1, "status": "invalid"},
            candidate,
            candidate | {"id": 3, "status": "accepted", "delta": 0.6},
        ]
        self.assertEqual(nearest(rows)["id"], 2)

    def test_tamper_rejected_before_unpacking(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "invalid.tar.xz"
            p.write_bytes(b"tamper")
            p.with_suffix(".json").write_text(json.dumps({"size": 6, "sha256": "0" * 64}))
            with self.assertRaisesRegex(ValueError, "checksum"):
                restore(p, Path(d) / "out")
            self.assertFalse((Path(d) / "out").exists())


if __name__ == "__main__":
    unittest.main()
