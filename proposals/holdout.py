"""Lock every selection before opening the common holdout, including all six V2 archives."""

from __future__ import annotations

import argparse
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from audit import audit, require
from final_test import final_test, select, verify_run
from proposals.attention import study as verify_attention
from proposals.pilot import PILOT
from proposals.pilot import verify as verify_pilot
from proposals.probe import study as verify_probe
from proposals.study import BASE, BRIDGE, FINAL, PRIMARY, SEEDS, roster, verify
from rsi.config import ROOT, read_json, sha256_file, write_json

PREVIOUS = ROOT / "evidence/reliability_plan.json"
PLAN = ROOT / "evidence/proposal_plan.json"


def jobs(root):
    return [*roster(root), *(("frozen", s, root / f"frozen_s{s}") for s in SEEDS)]


def previous_record(s):
    return next(r for r in read_json(PREVIOUS)["roster"] if r["run"] == f"robust_s{s}")


def match_frozen(seed, run):
    r = previous_record(seed)
    require(sha256_file(run / "summary.json") == r["summary_sha256"], "original search seal")
    summary = read_json(run / "summary.json")
    require(summary["best_lineage"] == r["lineage"], "original ancestry")
    for recipe, h in r["recipes"].items():
        require(sha256_file(run / recipe) == h, "original selected recipe")


def prepare(root, old):
    for seed in SEEDS:
        source = old / f"robust_s{seed}"
        dest = root / f"frozen_s{seed}"
        match_frozen(seed, source)
        require(dest.resolve() != source.resolve(), "keep previous study unchanged")
        if not dest.exists():
            shutil.copytree(
                source,
                dest,
                ignore=shutil.ignore_patterns(
                    "final",
                    "final_test.json",
                    "selection.json",
                    "validation_probe",
                    "interrupted-*",
                    "tmp*",
                ),
            )
        match_frozen(seed, dest)
        require(not (dest / "selection.json").exists(), "already selected")
    print("Copied six V2 search histories without prior final scores.")


def inspect(job):
    arm, s, path = job
    terminal = (path / "final_test.json").exists() and read_json(path / "final_test.json")[
        "status"
    ] == "complete"
    if arm == "frozen":
        match_frozen(s, path)
        report = audit(path, include_final=terminal)
    else:
        report = verify(arm, s, path, final=terminal)
    require(not report["source_changes"] and report["nodes"] == 31, "experiment implementation")
    cfg, _, _ = verify_run(path)
    require(not (set(cfg["eval"]["seeds"]) & set(FINAL)), "training seed overlap")
    require(
        (report["messages"] == 0 if arm == "uniform" else report["messages"] >= 35),
        "generator calls",
    )
    launch = read_json(path / "launch.json")
    return {
        k: launch[k] for k in ("source", "dataset_sha256", "baseline_sha256", "strategy_sha256")
    }


def expected(job):
    arm, s, path = job
    cfg, summary, archive = verify_run(path)
    ids = sorted({0, summary["best_id"]})
    locked = {
        "summary_sha256": sha256_file(path / "summary.json"),
        "nodes": ids,
        "seeds": FINAL,
        "recipes": {
            f"nodes/{i:04d}/recipe.py": archive.nodes[i]["artifacts"]["recipe.py"] for i in ids
        },
    }
    require(locked == read_json(path / "selection.json"), "locked endpoint")
    return {
        "arm": arm,
        "search": s,
        "name": path.name,
        "commit": read_json(path / "launch.json")["git_commit"],
        "lineage": summary["best_lineage"],
        "training": cfg["eval"]["seeds"],
        "selector_sha256": sha256_file(path / "selection.json"),
        **locked,
    }


def seal(root, plan, workers=4, check=False):
    roster_all = jobs(root)
    if not check:
        require(not plan.exists(), "plan exists")
        require(
            not any(
                (d / key).exists() for _, _, d in roster_all for key in ("final", "final_test.json")
            ),
            "premature scoring",
        )
    verify_pilot(PILOT)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        identities = list(pool.map(inspect, roster_all))
    require(all(x == identities[0] for x in identities), "unmatched initial states")
    verify_probe(root)
    verify_attention(root)
    if not check:
        for _, _, path in roster_all:
            select(path, FINAL)
    entries = [expected(j) for j in roster_all]
    result = {
        "protocol_sha256": sha256_file(ROOT / "docs/proposal_protocol.md"),
        "probe_protocol_sha256": sha256_file(ROOT / "docs/proposal_probe.md"),
        "probe_sha256": sha256_file(root / "v3_s0/proposal_probe/report.json"),
        "attention_protocol_sha256": sha256_file(ROOT / "docs/proposal_attention.md"),
        "attention_sha256": sha256_file(root / "v3_s0/attention_probe/report.json"),
        "pilot": {
            f: sha256_file(PILOT / f) for f in ("summary.json", "index.json", "cells.json.xz")
        },
        "original_v2_seal": sha256_file(PREVIOUS),
        "shared": identities[0],
        "primary": PRIMARY,
        "bridge": BRIDGE,
        "runs": entries,
    }
    if check:
        require(read_json(plan) == result, "proposal experiment plan mismatch")
    else:
        write_json(plan, result)
    print(
        "Verified",
        len(entries),
        "searches and",
        sum(len(t["nodes"]) for t in entries),
        "locked evaluations of",
        len(FINAL),
        "seeds each",
        flush=True,
    )
    return result


def evaluate(job):
    _, _, run = job
    final_test(run, FINAL)
    return audit(run)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["prepare", "seal", "verify", "test"])
    parser.add_argument("--old", type=Path, default=ROOT / "runs/reliability")
    parser.add_argument("--root", type=Path, default=BASE)
    parser.add_argument("--plan", type=Path, default=PLAN)
    parser.add_argument("--workers", type=int, default=4)
    a = parser.parse_args()
    if a.phase == "prepare":
        prepare(a.root, a.old)
    else:
        seal(a.root, a.plan, a.workers, check=a.phase != "seal")
        if a.phase == "test":
            with ProcessPoolExecutor(max_workers=a.workers) as pool:
                for info in pool.map(evaluate, jobs(a.root)):
                    print("Verified terminal scores", info["run"], flush=True)
