"""Training-seed sensitivity on the nearest edge to the gate, with no search updates."""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import mean, stdev

from audit import check_evaluation, require
from final_test import verify_run
from rsi.archive import decision
from rsi.config import read_json, sha256_file, write_json
from rsi.sandbox import protected_hashes, run_evaluator

SEEDS = list(range(200, 224))


def nearest(nodes):
    valid = [n for n in nodes[1:] if n["status"] != "invalid"]
    return min(valid, key=lambda n: (abs(n["delta"] - n["threshold"]), n["id"]))


def sensitivity(run, out, verify=False):
    cfg, _, archive = verify_run(run)
    if cfg["seed"] != 0 or len(cfg["eval"]["seeds"]) != 3 or set(SEEDS) & set(cfg["eval"]["seeds"]):
        raise ValueError(
            "This study uses search seed 0, three original seeds and fresh seeds 200–223"
        )
    child = nearest(archive.nodes)
    parent = archive.nodes[child["parent_id"]]
    blocks, paired, files = [], [], {}
    for pos in range(0, len(SEEDS), 3):
        seeds = SEEDS[pos : pos + 3]
        evaluations = []
        for node in [parent, child]:
            i = node["id"]
            path = out / f"block_{pos // 3:02d}/node_{i:04d}.json"
            if path.is_file() and (verify or read_json(path)["status"] == "ok"):
                ev = read_json(path)
            elif verify:
                raise ValueError(f"Missing sensitivity evaluation at {path}")
            else:
                require(
                    protected_hashes() == read_json(run / "protected_hashes.json"),
                    "evaluator changed",
                )
                ev = run_evaluator(
                    archive.folder(i) / "recipe.py",
                    run / "config.yaml",
                    path,
                    seeds=seeds,
                    timeout=cfg["eval"]["timeout"],
                )
            check_evaluation(ev, cfg["eval"], seeds, node["artifacts"]["recipe.py"])
            files[str(path.relative_to(out))] = sha256_file(path)
            evaluations.append(ev)
        p, c = evaluations
        result = decision({"score": p["score_mean"], "score_std": p["score_std"]}, c, cfg["loop"])
        blocks.append(
            result
            | {
                "seeds": seeds,
                "parent": p["score_mean"],
                "parent_sd": p["score_std"],
                "eval_seconds": p["eval_time"] + c["eval_time"],
                "epochs": sum(p["diagnostics"]["epochs_run"] + c["diagnostics"]["epochs_run"]),
            }
        )
        paired.extend(b - a for a, b in zip(p["scores"], c["scores"], strict=True))
        if not verify:
            print(
                f"{run.name} #{i} seeds {seeds} {result['status']} Δ={result['delta']:+.4f}",
                flush=True,
            )
    summary = {
        "run": run.name,
        "source_summary": sha256_file(run / "summary.json"),
        "parent": parent["id"],
        "child": child["id"],
        "original_status": child["status"],
        "original_delta": child["delta"],
        "original_threshold": child["threshold"],
        "n_accepted": sum(r["status"] == "accepted" for r in blocks),
        "mean_delta": mean(paired),
        "sd_delta": stdev(paired),
        "deltas": paired,
        "blocks": blocks,
        "artifacts": files,
    }
    if verify:
        require(summary == read_json(out / "sensitivity.json"), "seed sensitivity result")
    else:
        write_json(out / "sensitivity.json", summary)
    print(
        f"{run.name} #{child['id']} mean Δ={summary['mean_delta']:+.3f}, "
        f"accepted in {summary['n_accepted']}/{len(blocks)} blocks",
        flush=True,
    )
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    for path in a.runs:
        sensitivity(path, path.parent / "_sensitivity" / path.name, a.verify)
