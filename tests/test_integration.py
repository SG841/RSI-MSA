"""Short real subprocess tests on locally generated data."""

import contextlib
import io
import json
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx

import loop
from audit import audit
from final_test import final_test, select
from rsi.config import ROOT, load_config, read_json
from rsi.data import make_synthetic
from rsi.llm_client import ChatClient
from rsi.prompts import SYSTEM_META, SYSTEM_PROPOSE
from rsi.sandbox import protected_hashes, run_evaluator
from scripts.replay import RecordedClient


class ProtocolTests(unittest.TestCase):
    def test_openai_wire_roles_retry_and_accounting(self):
        requests = []

        def handler(request):
            obj = json.loads(request.content)
            requests.append(obj)
            if len(requests) == 1:
                return httpx.Response(503, json={"error": {"message": "busy"}})
            return httpx.Response(
                200,
                json={
                    "id": "fixture",
                    "created": 0,
                    "object": "chat.completion",
                    "model": "improver",
                    "choices": [
                        {
                            "index": 0,
                            "message": {
                                "role": "assistant",
                                "content": "<think>debug</think> done",
                            },
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 8, "total_tokens": 18},
                },
            )

        with patch.object(
            httpx.HTTPTransport, "handle_request", lambda _, request: handler(request)
        ):
            cfg = load_config()["llm"] | {"extra_body": {"top_k": 10}}
            client = ChatClient(cfg)
            with patch("rsi.llm_client.time.sleep") as sleep:
                self.assertEqual(client.chat(SYSTEM_PROPOSE, "## TASK: PROPOSE"), "done")
                sleep.assert_called_once_with(10)
                client.chat(SYSTEM_META, "## TASK: META")
            self.assertEqual([r["seed"] for r in requests], [0, 0, 2])
            self.assertEqual(requests[0]["messages"][0]["content"], SYSTEM_PROPOSE)
            self.assertEqual(requests[-1]["messages"][0]["content"], SYSTEM_META)
            self.assertEqual(requests[-1]["top_k"], 10)
            self.assertEqual(client.usage["calls"], 2)
            self.assertEqual(client.usage["prompt_tokens"], 20)
            self.assertEqual(client.usage["completion_tokens"], 16)
            self.assertIn("<think>", client.last["response"])


class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.path = Path(cls.tmp.name)
        source = cls.path / "tiny.pkl"
        make_synthetic(source, small=True)
        cls.cfg = load_config(
            overrides=[
                f"data.path={source}",
                "eval.device=cpu",
                "llm.provider=mock",
                "loop.iterations=2",
                "meta.every=1",
                "eval.seeds=[0]",
                "eval.max_epochs=1",
            ]
        )

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_early_abort_on_protected_change(self):
        run = self.path / "tamper"
        locks = protected_hashes()
        with patch(
            "loop.protected_hashes", side_effect=[locks, locks | {"rsi/data.py": "modified"}]
        ):
            with self.assertRaisesRegex(RuntimeError, "Integrity violation"):
                loop.search(self.cfg, run)
        self.assertFalse((run / "archive.jsonl").exists())
        self.assertEqual(read_json(run / "summary.json")["status"], "violation")
        self.assertEqual(read_json(run / "violation.json")["iteration"], 0)
        with self.assertRaises(ValueError):
            select(run, [100])

    def test_interruption_repair_seal_and_final(self):
        run = self.path / "resume"
        original = loop.try_proposal

        def interrupt(*args, **kwargs):
            if args[3] == 2:
                raise RuntimeError("simulated interruption")
            return original(*args, **kwargs)

        with contextlib.redirect_stdout(io.StringIO()):
            with (
                patch("loop.try_proposal", side_effect=interrupt),
                self.assertRaisesRegex(RuntimeError, "simulated"),
            ):
                loop.search(self.cfg, run)
            self.assertFalse((run / "summary.json").exists())
            self.assertTrue((run / "strategies/v1.md").is_file())
            with self.assertRaises(FileNotFoundError):
                select(run, [100])
            self.assertFalse((run / "selection.json").exists())
            summary = loop.search(self.cfg, run, resume=True)
            self.assertEqual(summary["n_repairs"], 1)
            self.assertEqual(summary["n_strategy_versions"], 2)
            self.assertTrue((run / "nodes/0001/llm_1_repair.md").is_file())
            with self.assertRaisesRegex(ValueError, "disjoint"):
                select(run, [0])
            self.assertFalse((run / "selection.json").exists())
            with self.assertRaisesRegex(ValueError, "Unknown"):
                select(run, [100], nodes=[88])
            first = final_test(run, [100], lineage=True)
            with patch("final_test.run_evaluator", side_effect=AssertionError("must not retrain")):
                self.assertEqual(first, final_test(run, [100], lineage=True))
            with self.assertRaisesRegex(ValueError, "locked"):
                select(run, [101], lineage=True)
        record = audit(run, with_data=True)
        self.assertEqual(record["nodes"], 3)
        client = RecordedClient(run, 2)
        with self.assertRaisesRegex(ValueError, "diverged"):
            client.chat(SYSTEM_PROPOSE, "wrong fingerprint")
        patch_path = run / "nodes/0001/diff.patch"
        patch_path.write_text("tampered")
        with self.assertRaisesRegex(ValueError, "Corrupt"):
            audit(run)

    def test_nan_loss_cannot_be_accepted(self):
        root = self.path / "bad"
        root.mkdir()
        src = (ROOT / "recipes/baseline.py").read_text()
        recipe = root / "nan.py"
        recipe.write_text(src.replace("return F.l1_loss", "return float('nan')*F.l1_loss"))
        import yaml

        (root / "config.yaml").write_text(yaml.safe_dump(self.cfg))
        ev = run_evaluator(recipe, root / "config.yaml", root / "out.json", timeout=90)
        self.assertEqual(ev["error_type"], "FloatingPointError")
        self.assertNotIn("score_mean", ev)
        # Test mode cannot be enabled by a path to an unsealed run.
        shutil.copyfile(ROOT / "recipes/baseline.py", recipe)
        ev = run_evaluator(
            recipe,
            root / "config.yaml",
            root / "out.json",
            timeout=90,
            final_test=True,
            seeds=[90],
            run=root,
        )
        self.assertEqual(ev["status"], "error")
        self.assertNotIn("test_mean", ev)


if __name__ == "__main__":
    unittest.main()
