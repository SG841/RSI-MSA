"""Matched MOSI searches. No part of this entry point runs a final evaluation."""

from __future__ import annotations

import argparse
import contextlib
import os
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from audit import audit
from loop import search as legacy_search
from reliability.gate import RULE
from reliability.search import search as robust_search
from rsi.config import ROOT, load_config, read_json
from rsi.data import split_dir

ARMS = ("legacy", "more", "robust")
SEARCH = list(range(6))
EXTRA = list(range(600, 609))
PRIMARY = list(range(2000, 2020))
BRIDGE = list(range(100, 105))
FINAL = PRIMARY + BRIDGE
DEFAULT_ROOT = ROOT / "runs/reliability"


def name(arm, seed):
    return f"{arm}_s{seed}"


def roster(root):
    return [(arm, seed, root / name(arm, seed)) for seed in SEARCH for arm in ARMS]


def configuration(arm, seed, port):
    if arm not in ARMS or seed not in SEARCH:
        raise ValueError("Unknown arm or search seed")
    cfg = load_config()
    cfg.update(seed=seed, exp_name=name(arm, seed))
    cfg["eval"].update(device="cpu", require_isolation=True)
    cfg["llm"].update(
        base_url=f"http://127.0.0.1:{port}/v1",
        model_revision="Qwen/Qwen3.5-9B@c202236235762e1c871ad0ccb60c8ee5ba337b9a",
        extra_body={
            "chat_template_kwargs": {"enable_thinking": False},
            "top_p": 0.8,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 1.5,
            "repetition_penalty": 1.0,
        },
    )
    if arm in {"more", "robust"}:
        cfg["eval"]["seeds"].extend(EXTRA)
    if arm == "robust":
        cfg["reliability"] = RULE.copy()
    return cfg


def check_completed(arm, seed, run):
    from urllib.parse import urlsplit

    saved = load_config(run / "config.yaml")
    port = urlsplit(saved["llm"]["base_url"]).port
    saved["data"].pop("manifest_sha256")
    if saved != configuration(arm, seed, port):
        raise ValueError(f"Unmatched settings for {run}")
    checked = audit(run, include_final=False)
    if checked["source_changes"]:
        raise ValueError(f"Code changed in {run}: {checked['source_changes']}")
    return checked


def run_one(arm, seed, run, port):
    cfg = configuration(arm, seed, port)
    if (run / "summary.json").exists():
        return check_completed(arm, seed, run)
    if (run / "selection.json").exists():
        raise ValueError(f"Already selected {run}")
    run.parent.mkdir(parents=True, exist_ok=True)
    with (run.parent / f"{run.name}.log").open("a", buffering=1) as out:
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
            try:
                search = robust_search if arm == "robust" else legacy_search
                search(cfg, run, resume=run.exists())
                return check_completed(arm, seed, run)
            except Exception:
                traceback.print_exc()
                raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=DEFAULT_ROOT, type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--port", type=int, default=int(os.getenv("PORT", "18081")))
    p.add_argument("--only", choices=[r.name for _, _, r in roster(DEFAULT_ROOT)], nargs="+")
    p.add_argument("--require-no-test-file", action="store_true")
    a = p.parse_args()
    os.chdir(ROOT)
    if a.require_no_test_file and (split_dir(load_config()["data"]["path"]) / "test.npz").exists():
        p.error("Use a search-only checkout with train, valid and manifest only")
    jobs = [r for r in roster(a.root) if not a.only or r[2].name in a.only]
    if not os.getenv("RSI_API_KEY"):
        os.environ["RSI_API_KEY"] = (ROOT / ".local/llm-key").read_text().strip()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        pending = {pool.submit(run_one, *job, a.port): job[2] for job in jobs}
        failed = []
        for future in as_completed(pending):
            run = pending[future]
            try:
                report = future.result()
            except Exception as exc:
                print(f"Interrupted {run}: {exc}", flush=True)
                failed.append(run.name)
            else:
                result = read_json(run / "summary.json")
                print(
                    f"Verified {run.name}, {report['messages']} messages, "
                    f"lineage={result['best_lineage']}, validation S={result['best_score']:.4f}",
                    flush=True,
                )
    if failed:
        raise SystemExit(f"Resume interrupted searches: {', '.join(failed)}")


if __name__ == "__main__":
    main()
