"""Exploratory validation-only probe of the highest-gain distinct rejected child."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from audit import check_evaluation, close, require
from final_test import verify_run
from reliability.diagnose import save_table
from reliability.gate import flips, predictions
from reliability.study import DEFAULT_ROOT, FINAL, roster
from rsi.config import read_json, sha256_file, write_json
from rsi.sandbox import run_evaluator

SEEDS = list(range(1100, 1120))


def choose(nodes):
    return max(
        (
            n
            for n in nodes[1:]
            if n["status"] == "rejected" and n["feedback"]["duplicate_of"] is None
        ),
        key=lambda n: (n["delta"], -n["id"]),
        default=None,
    )


def run_probe(run, verify=False):
    cfg, _, archive = verify_run(run)
    require("reliability" in cfg, "only the robust arm is eligible")
    require(not set(SEEDS).intersection([*FINAL, *cfg["eval"]["seeds"]]), "probe seed overlap")
    out = run / "validation_probe"
    node = choose(archive.nodes)
    result = {"run": run.name, "status": "no_candidate"}
    if not verify:
        require(not (run / "final").exists(), "probe must precede testing")
    if node is not None:
        result.update(
            status="ok",
            parent=node["parent_id"],
            child=node["id"],
            initial_gain=node["delta"],
            initial_blocked="|".join(node["feedback"]["blocked"]),
        )
        evaluations = []
        for role in ("parent", "child"):
            i = result[role]
            path = out / f"{role}.json"
            if not verify and not path.exists():
                run_evaluator(
                    archive.folder(i) / "recipe.py",
                    run / "config.yaml",
                    path,
                    seeds=SEEDS,
                    timeout=cfg["eval"]["timeout"],
                )
            ev = read_json(path)
            result[role + "_sha256"] = sha256_file(path)
            if ev["status"] != "ok":
                result.update(status="error", error_type=ev["error_type"])
                continue
            check_evaluation(ev, cfg["eval"], SEEDS, archive.nodes[i]["artifacts"]["recipe.py"])
            require(
                ev["source_sha256"] == read_json(run / "launch.json")["dataset_sha256"],
                "probe source",
            )
            evaluations.append(ev)
        if result["status"] == "ok":
            before, after = evaluations
            require(before["valid_labels"] == after["valid_labels"], "probe labels")
            y = np.asarray(before["valid_labels"])
            weak = flips(y, predictions(before), predictions(after), (y != 0) & (np.abs(y) < 1))
            diff = np.subtract(after["scores"], before["scores"])
            result.update(
                gain=float(diff.mean()),
                std=float(diff.std(ddof=1)),
                wins=int((diff > 0).sum()),
                weak_fixed=weak["fixed"],
                weak_broken=weak["broken"],
                mae_change=after["valid_mean"]["mae"] - before["valid_mean"]["mae"],
            )
    target = out / "result.json"
    if verify:
        close(read_json(target), result, f"probe {run.name}")
    else:
        write_json(target, result)
    return result


def collect(root, out):
    rows = [run_probe(run, True) for arm, _, run in roster(root) if arm == "robust"]
    save_table(out / "validation_probe.csv", rows)
    return rows


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--only", nargs="+", type=int, choices=list(range(6)))
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    jobs = [
        run
        for arm, seed, run in roster(a.root)
        if arm == "robust" and (not a.only or seed in a.only)
    ]
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for result in pool.map(run_probe, jobs, [a.verify] * len(jobs)):
            print(result, flush=True)
