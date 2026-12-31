"""Separate seal and estimates for the exploratory memory condition."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from audit import audit, close, require
from final_test import select
from reliability.analyze import read_final
from reliability.diagnose import describe, save_table, trials
from reliability.estimates import contrast, counts, summarize
from reliability.holdout import PLAN, _evaluate, complete_roster, expected, seal
from reliability.memory import STRATEGY, check_memory, generate, memory_roster
from reliability.study import ARMS, BRIDGE, DEFAULT_ROOT, FINAL, PRIMARY, SEARCH, name
from rsi.config import ROOT, read_json, sha256_file, write_json

MEMORY_PLAN = ROOT / "evidence/memory_plan.json"


def inspect(job):
    _, seed, run = job
    check_memory(seed, run)
    launch = read_json(run / "launch.json")
    require(read_json(run / "summary.json")["llm_usage"]["calls"] >= 35, "real generator")
    return launch


def lock(root, main, extra, workers, verify):
    if not verify:
        require(not extra.exists(), "exploration plan exists")
        for _, _, run in complete_roster(root) + memory_roster(root):
            require(
                not (run / "final").exists() and not (run / "final_test.json").exists(),
                "all choices must precede all tests",
            )
    main_info = seal(root, main, workers, verify=True)
    require(generate(root) == (ROOT / STRATEGY).read_text(), "validation memory reconstruction")
    jobs = memory_roster(root)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for launch in pool.map(inspect, jobs):
            require(
                all(
                    launch[k] == v for k, v in main_info["common"].items() if k != "strategy_sha256"
                ),
                "memory study consistency",
            )
    if not verify:
        for _, _, run in jobs:
            select(run, FINAL)
    data = {
        "main_plan": sha256_file(main),
        "protocol": sha256_file(ROOT / "docs/reliability_memory_protocol.md"),
        "memory": sha256_file(ROOT / STRATEGY),
        "roster": [expected(job) for job in jobs],
    }
    if verify:
        require(data == read_json(extra), "exploratory plan")
    else:
        write_json(extra, data)
    print("Verified the six exploratory selections and their validation-only memory.", flush=True)


def memory_scores(selected, y, groups, seeds, primary):
    idx = [FINAL.index(s) for s in seeds]
    pred = {k: np.stack([r["pred"][idx] for r in cases]) for k, cases in selected.items()}
    cells = {k: counts(y, v, groups) for k, v in pred.items()}
    summary = summarize(y, pred["memory"], cells["memory"])
    summary["valid"] = float(np.stack([r["valid"][idx] for r in selected["memory"]]).mean())
    summary["valid_by_search"] = [float(r["valid"][idx].mean()) for r in selected["memory"]]
    close(
        [float(r["scores"][idx].mean()) for r in selected["memory"]],
        summary["by_search"],
        "memory score",
    )
    diffs = {
        baseline: contrast(
            y, pred[baseline], pred["memory"], cells[baseline], cells["memory"], primary
        )
        for baseline in ("root", *ARMS)
    }
    return {
        "scores": summary,
        "contrasts": diffs,
        "distinct_predictions": len(
            {hashlib.sha256(p.astype("<f8").tobytes()).hexdigest() for p in pred["memory"]}
        ),
        **(
            {"stable_improvement": diffs["root"]["stable"] and diffs["legacy"]["stable"]}
            if primary
            else {}
        ),
    }


def analyze(root, out, main, extra, workers):
    lock(root, main, extra, workers, True)
    selected = {k: [] for k in ("root", *ARMS, "memory")}
    rows, searches, evaluations, sources = [], [], [], []
    common = None
    for seed in SEARCH:
        run = root / name("memory", seed)
        audit(run)
        nodes, info = trials("memory", seed, run)
        rows.extend(nodes)
        searches.append(info)
        index, base, best = read_final(run)
        if common is None:
            common = base
        sources.append(sha256_file(run / f"nodes/{index:04d}/recipe.py"))
        selected["root"].append(base)
        selected["memory"].append(best)
        for arm in ARMS:
            current = root / name(arm, seed)
            audit(current)
            _, reference, candidate = read_final(current)
            require(np.array_equal(reference["pred"], common["pred"]), "same primary root")
            selected[arm].append(candidate)
        require(np.array_equal(base["pred"], common["pred"]), "same exploratory root")
        for cases in selected.values():
            for k in ("y", "groups", "source"):
                require(np.array_equal(cases[-1][k], common[k]), f"same comparison {k}")
        for j, train in enumerate(FINAL):
            evaluations.append(
                {
                    "search": seed,
                    "train": train,
                    "endpoint": index,
                    "release": "primary" if train in PRIMARY else "bridge",
                    "root_valid": base["valid"][j],
                    "valid": best["valid"][j],
                    "root_test": base["scores"][j],
                    "test": best["scores"][j],
                    "delta": best["scores"][j] - base["scores"][j],
                }
            )
    report = {
        "guards": describe(rows, searches),
        "distinct_endpoint_files": len(set(sources)),
        "selected_source_hashes": sources,
        "primary": memory_scores(selected, common["y"], common["groups"], PRIMARY, True),
        "bridge": memory_scores(selected, common["y"], common["groups"], BRIDGE, False),
    }
    save_table(out / "memory_validation.csv", rows)
    save_table(out / "memory_searches.csv", searches)
    save_table(out / "memory_final_seeds.csv", evaluations)
    write_json(out / "memory.json", report)
    print("Exploratory comparison", report["primary"]["scores"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["seal", "verify", "test", "analyze"])
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--plan", type=Path, default=PLAN)
    p.add_argument("--extra-plan", type=Path, default=MEMORY_PLAN)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--out", type=Path, default=Path("analysis/output/reliability"))
    args = p.parse_args()
    if args.phase == "analyze":
        analyze(args.root, args.out, args.plan, args.extra_plan, args.workers)
    else:
        lock(args.root, args.plan, args.extra_plan, args.workers, args.phase != "seal")
        if args.phase == "test":
            with ProcessPoolExecutor(max_workers=args.workers) as pool:
                jobs = complete_roster(args.root) + memory_roster(args.root)
                for record in pool.map(_evaluate, jobs):
                    print("Tested and verified", record["run"], flush=True)
