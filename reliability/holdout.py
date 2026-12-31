"""Seal the full comparison before testing; audit the same plan on a different checkout."""

from __future__ import annotations

import argparse
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from audit import audit, require
from final_test import final_test, select, verify_run
from reliability.historical import HISTORY, recheck
from reliability.probe import run_probe
from reliability.study import (
    BRIDGE,
    DEFAULT_ROOT,
    FINAL,
    PRIMARY,
    check_completed,
    roster,
)
from rsi.config import ROOT, read_json, sha256_file, write_json

PLAN = ROOT / "evidence/reliability_plan.json"


def complete_roster(root):
    return [*roster(root), ("archived", 2, root / HISTORY)]


def _inspect(job):
    arm, seed, run = job
    if arm == "archived":
        recheck(run, verify=True)
        audit(run, include_final=False)
    else:
        check_completed(arm, seed, run)
        if arm == "robust":
            run_probe(run, verify=True)
    cfg, summary, archive = verify_run(run)
    launch = read_json(run / "launch.json")
    require(not set(FINAL).intersection(cfg["eval"]["seeds"]), "final seed overlap")
    require(
        cfg["data"]["dataset"] == "MOSI"
        and cfg["eval"]["require_isolation"]
        and len(archive.nodes) == 31
        and summary["llm_usage"]["calls"] >= 35,
        "expected thirty isolated trials and five reflections",
    )
    return {
        key: launch[key]
        for key in (
            "baseline_sha256",
            "strategy_sha256",
            "dataset_sha256",
            "dataset_kind",
            "source",
        )
    }


def expected(job):
    arm, seed, run = job
    cfg, summary, archive = verify_run(run)
    ids = sorted({0, summary["best_id"]})
    expected_lock = {
        "summary_sha256": sha256_file(run / "summary.json"),
        "seeds": FINAL,
        "nodes": ids,
        "recipes": {
            f"nodes/{i:04d}/recipe.py": archive.nodes[i]["artifacts"]["recipe.py"] for i in ids
        },
    }
    require(read_json(run / "selection.json") == expected_lock, f"{run.name} selected endpoints")
    return {
        "run": run.name,
        "arm": arm,
        "search_seed": seed,
        "search_training_seeds": cfg["eval"]["seeds"],
        "search_commit": read_json(run / "launch.json")["git_commit"],
        "lineage": summary["best_lineage"],
        "validation_gain": summary["best_score"] - summary["baseline_score"],
        "selection_sha256": sha256_file(run / "selection.json"),
        **expected_lock,
    }


def seal(root, plan, workers=1, verify=False):
    jobs = complete_roster(root)
    if not verify:
        require(not plan.exists(), "plan already exists, use verify")
        require(
            not any(
                (run / file).exists() for _, _, run in jobs for file in ("final", "final_test.json")
            ),
            "test data already evaluated",
        )
    with ProcessPoolExecutor(max_workers=workers) as pool:
        identities = list(pool.map(_inspect, jobs))
    require(
        all(x == identities[0] for x in identities), "shared data, starting point and evaluator"
    )
    if not verify:
        for _, _, run in jobs:
            select(run, FINAL)
    info = {
        "protocol_sha256": sha256_file(ROOT / "docs/reliability_protocol.md"),
        "historical_check": sha256_file(root / HISTORY / "recheck/decision.json"),
        "validation_probe": {
            run.name: sha256_file(run / "validation_probe/result.json")
            for arm, _, run in jobs
            if arm == "robust"
        },
        "primary_seeds": PRIMARY,
        "bridge_seeds": BRIDGE,
        "common": identities[0],
        "roster": [expected(job) for job in jobs],
    }
    if verify:
        require(info == read_json(plan), "pre-test roster differs")
    else:
        write_json(plan, info)
    total = sum(len(r["nodes"]) for r in info["roster"])
    print(
        f"Verified {len(jobs)} selections. {total} evaluations on {len(FINAL)} seeds.", flush=True
    )
    return info


def _evaluate(job):
    run = job[2]
    final_test(run, FINAL)
    return audit(run)


def evaluate(root, plan, workers):
    seal(root, plan, workers, verify=True)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for report in pool.map(_evaluate, complete_roster(root)):
            print("Tested and verified", report["run"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["seal", "verify", "test"])
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.phase == "test":
        evaluate(args.root, args.plan, args.workers)
    else:
        seal(args.root, args.plan, args.workers, verify=args.phase == "verify")
