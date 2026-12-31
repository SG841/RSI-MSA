"""Seal a completed run's choice, then retrain it on disjoint seeds and score once."""

from __future__ import annotations

import argparse
import os
from pathlib import Path

from rsi.archive import Archive
from rsi.config import ROOT, load_config, read_json, sha256_file, validate_seeds, write_json
from rsi.sandbox import protected_hashes, run_evaluator

DEFAULT_SEEDS = [100, 101, 102, 103, 104]


def verify_run(run):
    cfg = load_config(run / "config.yaml")
    summary = read_json(run / "summary.json")
    if summary.get("status") != "complete" or not summary.get("protected_files_intact"):
        raise ValueError("A complete, intact run is required")
    if protected_hashes() != read_json(run / "protected_hashes.json"):
        raise ValueError("Protected evaluator changed since search")
    if any(sha256_file(run / key) != digest for key, digest in summary["sealed"].items()):
        raise ValueError("Search seal mismatch")
    archive = Archive(run)
    if len(archive.nodes) != cfg["loop"]["iterations"] + 1:
        raise ValueError("Incomplete archive")
    for i in range(len(archive.nodes)):
        archive.verify_node(i)
    best = archive.best()
    if (
        best["id"] != summary["best_id"]
        or [n["id"] for n in archive.lineage(best["id"])] != summary["best_lineage"]
    ):
        raise ValueError("Inconsistent selection")
    return cfg, summary, archive


def select(run, seeds, lineage=False, top=0, nodes=None):
    cfg, summary, archive = verify_run(run)
    validate_seeds(seeds)
    if set(seeds) & set(cfg["eval"]["seeds"]):
        raise ValueError("Test seeds must be disjoint from search seeds")
    if top < 0:
        raise ValueError("top must be nonnegative")
    selected = list(summary["best_lineage"] if lineage else [0, summary["best_id"]])
    eligible = [n for n in archive.nodes if n["status"] != "invalid"]
    selected.extend(n["id"] for n in sorted(eligible, key=lambda n: -n["score"])[:top])
    selected.extend(nodes or [])
    selected = list(dict.fromkeys(selected))
    if set(selected) - {n["id"] for n in eligible}:
        raise ValueError("Unknown or invalid nodes")
    choice = {
        "summary_sha256": sha256_file(run / "summary.json"),
        "seeds": seeds,
        "nodes": selected,
        "recipes": {
            f"nodes/{i:04d}/recipe.py": archive.nodes[i]["artifacts"]["recipe.py"] for i in selected
        },
    }
    lock = run / "selection.json"
    if lock.exists() and read_json(lock) != choice:
        raise ValueError("Selection already locked. Resume with the exact original arguments.")
    if not lock.exists():
        write_json(lock, choice)
    return cfg, choice


def final_test(run, seeds, lineage=False, top=0, nodes=None):
    cfg, choice = select(run, seeds, lineage, top, nodes)
    path = run / "final_test.json"
    result = (
        read_json(path)
        if path.exists()
        else {
            "status": "running",
            "selection_sha256": sha256_file(run / "selection.json"),
            "seeds": seeds,
            "results": {},
        }
    )
    if result["selection_sha256"] != sha256_file(run / "selection.json"):
        raise ValueError("Final selection changed")
    for i in choice["nodes"]:
        row = result["results"].get(str(i))
        recipe = run / f"nodes/{i:04d}/recipe.py"
        out = run / f"final/{i:04d}/eval.json"
        if row and row["status"] == "ok":
            if sha256_file(out) != row["eval_sha256"]:
                raise ValueError(f"Test artifact changed for #{i}")
            print(f"#{i} verified, skipping", flush=True)
            continue
        ev = run_evaluator(
            recipe,
            run / "config.yaml",
            out,
            seeds=seeds,
            timeout=cfg["eval"]["timeout"],
            final_test=True,
            run=run,
        )
        keys = (
            "status",
            "score_mean",
            "score_std",
            "test_mean",
            "test_std",
            "test_score_mean",
            "test_score_std",
            "error_type",
            "error",
            "eval_time",
            "recipe_sha256",
        )
        row = {k: ev[k] for k in keys if k in ev}
        row["eval_sha256"] = sha256_file(out)
        result["results"][str(i)] = row
        write_json(path, result)
        if ev["status"] != "ok":
            raise RuntimeError(f"Final test failed for #{i}: {ev['error']}")
        print(
            f"#{i} fresh valid={ev['score_mean']:.4f} test={ev['test_score_mean']:.4f} "
            f"± {ev['test_score_std']:.4f}",
            flush=True,
        )
    result["status"] = "complete"
    write_json(path, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    parser.add_argument("--lineage", action="store_true")
    parser.add_argument("--top", type=int, default=0)
    parser.add_argument("--nodes", nargs="+", type=int)
    args = parser.parse_args()
    run = args.run.resolve()
    os.chdir(ROOT)
    final_test(run, args.seeds, args.lineage, args.top, args.nodes)


if __name__ == "__main__":
    main()
