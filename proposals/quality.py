"""Check the historical tree and both local decisions using validation records only."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from audit import close, require
from final_test import verify_run
from proposals.driver import LOOSE, RELAXED, STRICT, rule_for
from proposals.study import ARMS, BASE, roster
from reliability.diagnose import save_table
from reliability.gate import fingerprint, paired_decision
from rsi.config import read_json, write_json


def check_gates(parent, child, seen, loop):
    strict = loop | {"accept_min_delta": STRICT[0], "accept_k": STRICT[1]}
    loose = loop | {"accept_min_delta": LOOSE[0], "accept_k": LOOSE[1]}
    a = paired_decision(parent, child, seen, strict, rule_for("edit"))
    b = paired_decision(parent, child, seen, loose, rule_for("v3"))
    require(not (a["status"] == "accepted" and b["status"] != "accepted"), "monotone relaxation")
    return a, b


def trace(arm, seed, run):
    cfg, summary, archive = verify_run(run)
    seen = {}
    rows = []
    valid = {}
    for n in archive.nodes:
        i = n["id"]
        if n["status"] != "invalid":
            valid[i] = read_json(archive.folder(i) / "eval.json")
        if i == 0:
            seen[fingerprint(valid[0])] = 0
            continue
        row = {
            "arm": arm,
            "search": seed,
            "run": run.name,
            "id": i,
            "parent": n["parent_id"],
            "version": n["strategy_version"],
            "status": n["status"],
            "op": n.get("op", ""),
            "category": n["category"],
            "score": n["score"],
            "delta": n["delta"],
            "error": n["error_type"],
            "repairs": n["n_repairs"],
            "epochs": n["epochs"],
        }
        rows.append(row)
        if n["status"] == "invalid":
            continue
        a, b = check_gates(valid[n["parent_id"]], valid[i], seen, cfg["loop"])
        actual = b if arm in RELAXED else a
        close(actual["delta"], n["delta"], "candidate gain")
        require(n["status"] == actual["status"], "recorded gate")
        fb = actual["feedback"]
        key = actual["prediction_sha256"]
        row.update(
            novel=key not in seen,
            duplicate_of=seen.get(key),
            unique_positive=key not in seen and n["delta"] > 0,
            strict_accept=a["status"] == "accepted",
            loose_accept=b["status"] == "accepted",
            strict_threshold=a["threshold"],
            loose_threshold=b["threshold"],
            se=a["se"],
            strict_block="|".join(a["feedback"]["blocked"]),
            loose_block="|".join(b["feedback"]["blocked"]),
            seed_wins=fb["seed_wins"],
            confirm=fb["confirm_gain"],
            weak_fixes=fb["weak"]["fixed"],
            weak_breaks=fb["weak"]["broken"],
            weak_net=fb["weak"]["net"],
            positive_net=fb["all"]["positive_net"],
            negative_net=fb["all"]["negative_net"],
            all_fixes=fb["all"]["fixed"],
            all_breaks=fb["all"]["broken"],
            video_wins=fb["positive_deletions"],
            mae_change=fb["mae_change"],
            prediction=key,
            recipe=n["artifacts"]["recipe.py"],
        )
        seen.setdefault(key, i)
    accepted = [row for row in rows if row["status"] == "accepted"]
    best = archive.best()
    return rows, {
        "arm": arm,
        "search": seed,
        "run": run.name,
        "best": best["id"],
        "lineage": " -> ".join(map(str, summary["best_lineage"])),
        "depth": len(summary["best_lineage"]) - 1,
        "search_score": best["score"],
        "search_gain": best["score"] - valid[0]["score_mean"],
        "valid": len(valid) - 1,
        "accepted": len(accepted),
        "novel": len(seen) - 1,
        "new_positive": sum(r.get("unique_positive", False) for r in rows),
        "accepted_from_nonroot": sum(r["parent"] != 0 for r in accepted),
        "trials_from_nonroot": sum(r["parent"] != 0 for r in rows),
        "repair_count": summary["n_repairs"],
        "epochs": summary["completed_epochs"],
        "calls": summary["llm_usage"]["calls"],
        "tokens": sum(
            summary["llm_usage"].get(k, 0) for k in ("prompt_tokens", "completion_tokens")
        ),
        "wall_sec": summary["wall_time_sec"],
        "winner_code": best["artifacts"]["recipe.py"],
        "winner_pred": fingerprint(valid[best["id"]]),
    }


def summarize(rows, runs):
    good = [r for r in rows if r["status"] != "invalid"]
    novel = [r for r in good if r["novel"]]
    switched = [r for r in good if r["loose_accept"] and not r["strict_accept"]]
    return {
        "trials": len(rows),
        "valid": len(good),
        "invalid": len(rows) - len(good),
        "repeated": len(good) - len(novel),
        "new_predictions": len(novel),
        "distinct_across_searches": len({r["prediction"] for r in novel}),
        "distinct_terminal_predictions": len({r["winner_pred"] for r in runs}),
        "distinct_terminal_sources": len({r["winner_code"] for r in runs}),
        "nonroot": sum(r["best"] > 0 for r in runs),
        "mean_gain": float(np.mean([r["search_gain"] for r in runs])),
        "strict_local": sum(r["strict_accept"] for r in good),
        "loose_local": sum(r["loose_accept"] for r in good),
        "switch_reasons": dict(Counter(r["strict_block"] for r in switched)),
        "invalid_reasons": dict(Counter(r["error"] for r in rows if r["status"] == "invalid")),
        "positive_fraction": sum(r["unique_positive"] for r in good) / len(rows),
        "early_positive": sum(r["unique_positive"] for r in good if r["id"] <= 5),
        "winner_depths": [r["depth"] for r in runs],
        **{
            k: sum(r[k] for r in runs)
            for k in (
                "new_positive",
                "accepted",
                "accepted_from_nonroot",
                "trials_from_nonroot",
                "repair_count",
                "epochs",
                "calls",
                "tokens",
            )
        },
    }


def analyze(root, out):
    rows, searches = [], []
    for arm, s, path in roster(root):
        entries, run = trace(arm, s, path)
        rows.extend(entries)
        searches.append(run)
    stats = {
        arm: summarize(
            [r for r in rows if r["arm"] == arm], [r for r in searches if r["arm"] == arm]
        )
        for arm in ARMS
    }
    save_table(out / "trials.csv", rows)
    save_table(out / "searches.csv", searches)
    write_json(out / "quality.json", stats)
    return stats


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=BASE)
    p.add_argument("--out", type=Path, default=Path("analysis/output/proposals"))
    args = p.parse_args()
    print(analyze(args.root, args.out))
