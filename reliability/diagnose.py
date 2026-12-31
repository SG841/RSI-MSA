"""Counterfactual *local* checks on already generated validation candidates.

No changes to the search state, and no test predictions. A different acceptance
decision could have changed every later proposal. Do not extrapolate a trajectory.
"""

from __future__ import annotations

import argparse
import csv
import math
from collections import Counter
from pathlib import Path

import numpy as np

from final_test import verify_run
from reliability.gate import RULE, fingerprint, paired_decision
from reliability.study import ARMS, DEFAULT_ROOT, EXTRA, roster
from rsi.config import read_json, write_json


def save_table(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def old_decision(parent, child, limit, loop):
    a, b = (np.array(r["scores"][:limit]) for r in (parent, child))
    se = math.sqrt((a.var() + b.var()) / limit)
    return bool(b.mean() - a.mean() > max(loop["accept_min_delta"], loop["accept_k"] * se))


def trials(arm, seed, run):
    cfg, summary, archive = verify_run(run)
    records = [read_json(archive.folder(n["id"]) / "eval.json") for n in archive.nodes]
    root = records[0]
    seen = {fingerprint(root): 0}
    rows = []
    for node in archive.nodes[1:]:
        i, pid = node["id"], node["parent_id"]
        row = {
            "run": run.name,
            "arm": arm,
            "search": seed,
            "trial": i,
            "parent": pid,
            "policy": node["strategy_version"],
            "status": node["status"],
            "category": node["category"],
            "repairs": node["n_repairs"],
            "epochs": node["epochs"],
            "error": node["error_type"],
            "score": node["score"],
            "gain": node["delta"],
            "threshold": node["threshold"],
        }
        rows.append(row)
        if node["status"] == "invalid":
            continue
        parent, ev = records[pid], records[i]
        digest = fingerprint(ev)
        row.update(
            same_as_parent=fingerprint(parent) == digest,
            duplicate_of=seen.get(digest),
            old_3=old_decision(parent, ev, 3, cfg["loop"]),
            trained=len(ev["seeds"]),
            mae=ev["valid_mean"]["mae"],
        )
        if arm in {"robust", "more", "memory"}:
            n = 3 + len(EXTRA)
            gate = paired_decision(parent, ev, seen, cfg["loop"], RULE)
            fb = gate["feedback"]
            row.update(
                old_12=old_decision(parent, ev, n, cfg["loop"]),
                paired_pass=gate["status"] == "accepted",
                paired_threshold=gate["threshold"],
                pilot_gain=fb["pilot_gain"],
                confirm_gain=fb["confirm_gain"],
                wins=fb["seed_wins"],
                mae_change=fb["mae_change"],
                fixes=fb["all"]["fixed"],
                breaks=fb["all"]["broken"],
                weak_fixes=fb["weak"]["fixed"],
                weak_breaks=fb["weak"]["broken"],
                video_wins=fb["positive_deletions"],
                blocked="|".join(fb["blocked"]),
                signal=fb["policy_signal"],
            )
        key = {
            "legacy": "old_3",
            "more": "old_12",
            "robust": "paired_pass",
            "memory": "paired_pass",
        }
        expected = row[key[arm]]
        if expected != (node["status"] == "accepted"):
            raise ValueError(f"Different decision at {run.name} #{i}")
        seen.setdefault(digest, i)
    return rows, {
        "arm": arm,
        "search": seed,
        "run": run.name,
        "endpoint": summary["best_id"],
        "lineage": " -> ".join(map(str, summary["best_lineage"])),
        "validation": summary["best_score"],
        "search_gain": summary["best_score"] - summary["baseline_score"],
        "accepted": summary["n_accepted"],
        "invalid": summary["n_invalid"],
        "repairs": summary["n_repairs"],
        "epochs": summary["completed_epochs"],
        "calls": summary["llm_usage"]["calls"],
        "tokens": sum(summary["llm_usage"][k] for k in ("prompt_tokens", "completion_tokens")),
        "wall_seconds": summary["wall_time_sec"],
        "distinct_from_archive": len(seen) - 1,
        "accepted_children": sum(r["parent"] != 0 and r["status"] == "accepted" for r in rows),
        "nonroot_proposals": sum(r["parent"] != 0 for r in rows),
    }


def guard_effect(rows):
    bad = [r["blocked"].split("|") if r["blocked"] else [] for r in rows]
    return {
        "n": len(rows),
        "would_accept": sum(not reasons for reasons in bad),
        "blocked_by": dict(Counter(k for reasons in bad for k in reasons)),
        "only_blocker": dict(Counter(ks[0] for ks in bad if len(ks) == 1)),
    }


def describe(rows, runs):
    usable = [r for r in rows if r["status"] != "invalid"]
    out = {
        "trials": len(rows),
        "valid": len(usable),
        "decisions": dict(Counter(r["status"] for r in rows)),
        "avg_search_gain": float(np.mean([r["search_gain"] for r in runs])),
        "endpoint_not_root": sum(r["endpoint"] != 0 for r in runs),
        "repeats": sum(r["duplicate_of"] is not None for r in usable),
        "same_as_parent": sum(r["same_as_parent"] for r in usable),
        "categories": dict(Counter(r["category"] for r in rows)),
        "valid_nonroot_trainings": sum(r["trained"] for r in usable),
        "old_3_passes": sum(r["old_3"] for r in usable),
        **{
            k: sum(r[k] for r in runs)
            for k in (
                "distinct_from_archive",
                "accepted_children",
                "nonroot_proposals",
                "epochs",
                "calls",
                "tokens",
                "repairs",
            )
        },
    }
    if runs[0]["arm"] != "legacy":
        out.update(
            all_guards=guard_effect(usable),
            among_old_3=guard_effect([r for r in usable if r["old_3"]]),
            among_old_12=guard_effect([r for r in usable if r["old_12"]]),
            new_only=sum(not r["old_12"] and r["paired_pass"] for r in usable),
        )
    return out


def analyze(root, out):
    rows, runs = [], []
    for arm, seed, run in roster(root):
        data, info = trials(arm, seed, run)
        rows.extend(data)
        runs.append(info)
    result = {
        arm: describe([r for r in rows if r["arm"] == arm], [r for r in runs if r["arm"] == arm])
        for arm in ARMS
    }
    save_table(out / "validation.csv", rows)
    save_table(out / "searches.csv", runs)
    write_json(out / "guards.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--out", type=Path, default=Path("analysis/output/reliability"))
    args = p.parse_args()
    print(analyze(args.root, args.out))
