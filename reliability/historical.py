"""Recheck the old, already selected #10 on validation only, in a separate copy."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from audit import audit, check_evaluation, close, require
from final_test import verify_run
from reliability.gate import RULE, fingerprint, paired_decision
from reliability.study import DEFAULT_ROOT, EXTRA
from rsi.config import ROOT, read_json, sha256_file, write_json
from rsi.sandbox import run_evaluator

HISTORY = "archived_s2"


def check_identity(run):
    original = read_json(ROOT / "evidence/study.tar.json")["seals"]
    require(
        sha256_file(run / "summary.json") == original["full_s2/summary.json"],
        "historical full_s2 search identity",
    )
    old = {v["run"]: v for v in read_json(ROOT / "evidence/holdout_plan.json")}
    for name, expected in (("full", [0]), ("full_s1", [0]), ("full_s2", [0, 10])):
        require(old[name]["nodes"] == expected, f"original {name} selection")
    archive = verify_run(run)[2]
    for i in (0, 10):
        require(
            archive.nodes[i]["artifacts"]["recipe.py"]
            == old["full_s2"]["recipes"][f"nodes/{i:04d}/recipe.py"],
            "original recipe",
        )


def prepare(source, run):
    check_identity(source)
    require(source.resolve() != run.resolve(), "historical comparison must be a new copy")
    if not run.exists():
        shutil.copytree(
            source,
            run,
            ignore=shutil.ignore_patterns("selection.json", "final", "final_test.json"),
        )
    check_identity(run)
    require(not (run / "selection.json").exists(), "comparison already locked")
    audit(run, include_final=False)


def recheck(run, verify=False):
    check_identity(run)
    cfg, _, archive = verify_run(run)
    original = cfg["eval"]["seeds"]
    require(original == [0, 1, 2], "historical seeds")
    folder = run / "recheck"
    data = []
    for i in (0, 10):
        path = folder / f"{i:04d}.json"
        if not verify and not path.exists():
            run_evaluator(
                archive.folder(i) / "recipe.py",
                run / "config.yaml",
                path,
                seeds=original + EXTRA,
                timeout=cfg["eval"]["timeout"],
            )
        ev = read_json(path)
        check_evaluation(
            ev, cfg["eval"], original + EXTRA, archive.nodes[i]["artifacts"]["recipe.py"]
        )
        require(ev["source_sha256"] == read_json(run / "launch.json")["dataset_sha256"], "data")
        base = read_json(archive.folder(i) / "eval.json")
        close(base["scores"], ev["scores"][:3], "original validation scores", 0)
        for left, right in zip(base["per_seed"], ev["per_seed"][:3], strict=True):
            close(left["valid_pred"], right["valid_pred"], "original validation predictions", 0)
        data.append(ev)
    # Inequality on the prefix rules out equality over the entire 12-seed vector.
    head = fingerprint(read_json(archive.folder(10) / "eval.json"))
    for i in range(10):
        if archive.nodes[i]["status"] != "invalid":
            early = read_json(archive.folder(i) / "eval.json")
            require(fingerprint(early) != head, "historical prefix must be distinct")
    result = paired_decision(*data, {fingerprint(data[0]): 0}, cfg["loop"], RULE)
    result["inputs"] = {f"{i:04d}": sha256_file(folder / f"{i:04d}.json") for i in (0, 10)}
    result["score_means"] = [ev["score_mean"] for ev in data]
    if verify:
        close(read_json(folder / "decision.json"), result, "historical recheck")
    else:
        write_json(folder / "decision.json", result)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("runs/_verified/full_s2"))
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    destination = args.root / HISTORY
    if not args.verify:
        prepare(args.source, destination)
    print(recheck(destination, args.verify))
