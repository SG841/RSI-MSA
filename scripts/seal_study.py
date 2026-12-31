"""Freeze every MOSI lineage before the first test evaluation, or check the frozen roster."""

from __future__ import annotations

import argparse
from pathlib import Path

from audit import audit, require
from final_test import DEFAULT_SEEDS, select, verify_run
from rsi.config import read_json, sha256_file, write_json
from scripts.study import ARMS


def roster(root):
    return [root / (arm + suffix) for suffix in ("", "_s1", "_s2") for arm in (*ARMS, "guided")]


def seal(root, out, verify=False):
    runs = roster(root)
    if not verify:
        require(
            not any((run / "final_test.json").exists() or (run / "final").exists() for run in runs),
            "holdout evaluation already started",
        )
        require(not out.exists(), "plan file already exists. Use --verify.")
    info = []
    for run in runs:
        cfg, summary, archive = verify_run(run)
        require(
            cfg["data"]["dataset"] == "MOSI" and len(archive.nodes) == 31,
            "expected 30 MOSI proposals",
        )
        checked = audit(run, include_final=False)
        require(not checked["source_changes"], "search source changed")
        info.append((run, cfg, summary, archive))
    plans = []
    for run, cfg, summary, archive in info:
        if not verify:
            select(run, DEFAULT_SEEDS, lineage=True)
        selection = read_json(run / "selection.json")
        ids = summary["best_lineage"]
        expected = {
            "nodes": ids,
            "seeds": DEFAULT_SEEDS,
            "summary_sha256": sha256_file(run / "summary.json"),
            "recipes": {
                f"nodes/{i:04d}/recipe.py": archive.nodes[i]["artifacts"]["recipe.py"] for i in ids
            },
        }
        require(selection == expected, f"pre-selected lineage changed: {run.name}")
        plans.append(
            {
                "run": run.name,
                "search_seed": cfg["seed"],
                "training_seeds": cfg["eval"]["seeds"],
                "validation_score": summary["best_score"],
                "selection_sha256": sha256_file(run / "selection.json"),
                **selection,
            }
        )
    if verify:
        require(read_json(out) == plans, "roster mismatch")
    else:
        write_json(out, plans)
    print(
        f"Verified {len(plans)} selections, {sum(len(p['nodes']) for p in plans)} evaluations",
        flush=True,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs"))
    p.add_argument("--out", type=Path, default=Path("analysis/output/holdout_plan.json"))
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    seal(a.root, a.out, a.verify)
