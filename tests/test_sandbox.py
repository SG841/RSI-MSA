import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from rsi.config import ROOT, load_config
from rsi.meta import assess, decayed_score, normalized_gain, window_stats
from rsi.sandbox import protected_hashes, run_evaluator, static_check

BASE = (ROOT / "recipes/baseline.py").read_text()


class GuardTests(unittest.TestCase):
    def test_baseline(self):
        self.assertEqual(static_check(BASE), (True, "ok"))
        self.assertEqual(len(protected_hashes()), 6)

    def test_blocked(self):
        cases = [
            'open("input")',
            "import os",
            "import pickle",
            "getattr(x,'foo')",
            'torch.load("weights")',
            "torch.manual_seed(0)",
            "x.__bases__",
            "import torch.hub",
            "from torch import load as helper",
            "from torch.utils.data import Dataset",
            "from . import data",
            "import torch.distributed as d",
            "from numpy import fromfile",
            's = "AlIgNeD_50"',
            's = "regression_labels"',
            's = "abc.pkl"',
            "torch.nn.Linear = x",
            "from torch import multiprocessing",
            "x = ",
            "\n" * 601,
        ]
        for bad in cases:
            with self.subTest(bad=bad[:80]):
                self.assertFalse(static_check(BASE + "\n" + bad)[0])
        for symbol in ("compute_loss", "build_model", "CONFIG"):
            self.assertFalse(static_check(BASE.replace(symbol, "MISSING"))[0])

    def test_timeout_never_reuses_output(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d) / "eval.json"
            out.write_text('{"status":"ok"}')
            r = run_evaluator("recipes/baseline.py", "configs/default.yaml", out, timeout=0.001)
            self.assertEqual(r["error_type"], "Timeout")

    @unittest.skipUnless(sys.platform == "linux", "Linux-specific worker hardening")
    def test_os_policy_in_separate_worker(self):
        code = """
from rsi.sandbox import restrict_cpu_worker
import socket
policy = restrict_cpu_worker()
if policy=='process-only':
    raise SystemExit(77)
for action in (lambda: open('recipes/baseline.py'), socket.socket):
    try:
        action()
    except PermissionError:
        pass
    else:
        raise RuntimeError('Access should have failed')
"""
        p = subprocess.run([sys.executable, "-c", code], cwd=ROOT)
        if p.returncode == 77:
            self.skipTest("No Landlock or libseccomp")
        self.assertEqual(p.returncode, 0)


def row(parent, delta, status="accepted"):
    return dict(parent_score=parent, delta=delta, status=status)


class MetaTests(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config()["meta"]

    def test_three_windows(self):
        early = [row(83, 0.9)] * 5
        late = [row(87.5, 0.45)] * 5
        broken = [row(90, 3)] * 2 + [row(90, None, "invalid")] * 3
        c0, _, _, _, _ = assess([], 0, None, early, self.cfg)
        c1, table, inc, reverted, _ = assess([c0], 1, 0, late, self.cfg)
        self.assertEqual(inc, 1)
        self.assertFalse(reverted)
        self.assertAlmostEqual(table[0]["decayed_score"], 0.85)
        self.assertAlmostEqual(c1["mean_norm_delta"], 1)
        c2, _, inc, reverted, _ = assess([c0, c1], 2, 1, broken, self.cfg)
        self.assertGreater(c2["raw_efficiency"], c1["raw_efficiency"])
        self.assertTrue(c2["hard_reverted"])
        self.assertTrue(reverted)
        self.assertEqual(inc, 1)

    def test_decay_and_normalization_are_individually_pivotal(self):
        early = [row(83, 0.90)] * 5
        later = [row(87.5, 0.36)] * 5
        c0, *_ = assess([], 0, None, early, self.cfg)
        c1, _, inc, *_ = assess([c0], 1, 0, later, self.cfg)
        self.assertAlmostEqual(c0["raw_efficiency"], 1.0)
        self.assertAlmostEqual(c1["raw_efficiency"], 0.9)
        self.assertEqual(inc, 1)
        self.assertEqual(assess([c0], 1, 0, later, self.cfg | {"stale_decay": 1})[2], 0)
        fixed = [n | {"parent_score": 83} for n in later]
        self.assertEqual(assess([c0], 1, 0, fixed, self.cfg)[2], 0)

    def test_clip_negative_and_empty(self):
        self.assertAlmostEqual(normalized_gain(-99, 100, self.cfg), -10)
        self.assertAlmostEqual(normalized_gain(99, 100, self.cfg), 15)
        self.assertGreater(normalized_gain(0.25, 83, self.cfg), 0)
        neg = window_stats([row(88, -1, "rejected")], self.cfg)
        self.assertLess(neg["raw_efficiency"], 0)
        self.assertEqual(
            decayed_score(neg | {"window_idx": 0}, 100, self.cfg), neg["raw_efficiency"]
        )
        self.assertEqual(window_stats([row(0, None, "invalid")], self.cfg)["mean_norm_delta"], -1)

    def test_boundaries_and_ties(self):
        ok = row(83, 0.5)
        bad = row(83, None, "invalid")
        cfg = self.cfg | {"stale_decay": 1}
        c0, _, _, _, _ = assess([], 0, None, [ok] * 4, cfg)
        _, _, inc, _, _ = assess([c0], 1, 0, [ok] * 4, cfg)
        self.assertEqual(inc, 1)
        cur, _, _, _, _ = assess([c0], 1, 0, [bad] + [ok] * 3, cfg)
        self.assertTrue(cur["hard_reverted"])  # jump == 0.25
        cur, _, _, _, _ = assess([], 0, None, [bad] * 2 + [ok] * 3, cfg)
        self.assertFalse(cur["hard_reverted"])  # invalid == 0.40
        cur, _, _, _, _ = assess([], 0, None, [bad] * 5, cfg)
        self.assertTrue(cur["hard_reverted"])  # no alternative yet
        cur2, _, inc, reverted, _ = assess([cur], 1, 0, [bad] * 5, cfg)
        self.assertTrue(reverted)
        self.assertEqual(inc, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
