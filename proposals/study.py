"""Matched 2 x 2 plus uniform-menu control. This module never scores the test split."""

from __future__ import annotations

import argparse
import contextlib
import os
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import urlsplit

from audit import audit
from proposals.driver import LOOSE, RELAXED, rule_for, search
from reliability.search import search as previous
from reliability.study import configuration as old_configuration
from rsi.config import ROOT, load_config, read_json, validate
from rsi.data import split_dir

ARMS = ("v2", "gate", "edit", "v3", "uniform")
SEEDS = list(range(6))
TRAIN = list(range(3000, 3012))
PRIMARY = list(range(4000, 4020))
BRIDGE = list(range(2000, 2020))
FINAL = PRIMARY + BRIDGE
BASE = ROOT / "runs/proposals"


def roster(root):
    return [(a, s, root / f"{a}_s{s}") for s in SEEDS for a in ARMS]


def setup(arm, seed, port=18081):
    if arm not in ARMS or seed not in SEEDS:
        raise ValueError("Study condition")
    cfg = old_configuration("robust", seed, port)
    cfg["exp_name"] = f"{arm}_s{seed}"
    cfg["eval"]["seeds"] = TRAIN.copy()
    if arm != "v2":
        cfg["proposal_study"] = arm
    if arm in RELAXED:
        cfg["reliability"] = rule_for(arm)
        cfg["loop"].update(accept_min_delta=LOOSE[0], accept_k=LOOSE[1])
    if arm == "uniform":
        cfg["improver"]["type"] = "random"
        cfg["meta"]["enabled"] = False
    validate(cfg)
    return cfg


def verify(arm, seed, run, final=False):
    cfg = load_config(run / "config.yaml")
    cfg["data"].pop("manifest_sha256")
    if cfg != setup(arm, seed, urlsplit(cfg["llm"]["base_url"]).port):
        raise ValueError(f"Unmatched study run {run.name}")
    record = audit(run, include_final=final)
    if record["source_changes"] or record["nodes"] != 31:
        raise ValueError(f"Modified or incomplete {run.name}")
    return record


def run_one(arm, seed, run, port):
    if not (run / "summary.json").exists():
        if (run / "selection.json").exists():
            raise ValueError("A choice was already locked")
        cfg = setup(arm, seed, port)
        run.parent.mkdir(exist_ok=True, parents=True)
        controller = previous if arm == "v2" else search
        with (run.parent / f"{run.name}.log").open("a", buffering=1) as log:
            with contextlib.redirect_stdout(log), contextlib.redirect_stderr(log):
                try:
                    controller(cfg, run, resume=run.exists())
                except Exception:
                    traceback.print_exc()
                    raise
    record = verify(arm, seed, run)
    return record["messages"], read_json(run / "summary.json")["best_lineage"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=BASE)
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "18081")))
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--only", nargs="+", choices=ARMS, default=ARMS)
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=SEEDS)
    parser.add_argument("--require-no-test-file", action="store_true")
    a = parser.parse_args()
    os.chdir(ROOT)
    data_path = Path(load_config()["data"]["path"])
    if a.require_no_test_file and (
        data_path.exists() or (split_dir(data_path) / "test.npz").exists()
    ):
        parser.error("Use a search-only checkout")
    if set(a.only) - {"uniform"} and not os.getenv("RSI_API_KEY"):
        os.environ["RSI_API_KEY"] = (ROOT / ".local/llm-key").read_text().strip()
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        jobs = {
            pool.submit(run_one, arm, seed, path, a.port): path.name
            for arm, seed, path in roster(a.root)
            if arm in a.only and seed in a.seeds
        }
        failed = []
        for job in as_completed(jobs):
            try:
                calls, lineage = job.result()
                print(f"Verified {jobs[job]}: {calls} messages, lineage {lineage}", flush=True)
            except Exception as e:
                failed.append(jobs[job])
                print(f"Interrupted {jobs[job]}: {e}", flush=True)
        if failed:
            raise SystemExit(f"Resume outstanding work {failed}")
