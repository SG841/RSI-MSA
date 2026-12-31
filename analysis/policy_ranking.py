"""Re-rank recorded strategy windows. This never claims a counterfactual search score."""

from __future__ import annotations

import argparse
from pathlib import Path

from analysis.contrasts import as_csv
from audit import audit, require
from rsi.archive import Archive, read_lines
from rsi.config import load_config, write_json
from rsi.meta import decayed_score, window_stats


def choose(table, score, hard=True):
    pool = table
    if hard:
        if len(table) > 1 and table[-1]["hard_reverted"]:
            pool = table[:-1]
        pool = [r for r in pool if not r["hard_reverted"]] or pool
    return max(pool, key=lambda r: (score(r), r["version"]))["version"]


def ranks(run):
    audit(run)
    cfg = load_config(run / "config.yaml")["meta"]
    nodes = Archive(run).nodes
    constant = {}
    for m in read_lines(run / "strategies/strategy_log.jsonl"):
        k = m["window_idx"]
        window = nodes[m["first"] : m["last"] + 1]
        fixed = [n | {"parent_score": nodes[0]["score"]} for n in window]
        constant[m["version"]] = window_stats(fixed, cfg)["raw_efficiency"]
        t = m["table"]

        def actual(x, k=k):
            return decayed_score(x, k, cfg)

        def fixed_gap(x, k=k):
            return decayed_score(x | {"raw_efficiency": constant[x["version"]]}, k, cfg)

        observed = choose(t, actual)
        require(observed == m["incumbent"], "unexpected strategy ranking")
        yield {
            "run": run.name,
            "window": k,
            "event": m["event"],
            "actual": observed,
            "no_decay": choose(t, lambda r: r["raw_efficiency"]),
            "fixed_headroom": choose(t, fixed_gap),
            "no_hard_guard": choose(t, actual, hard=False),
            "rate_only": choose(t, lambda r: r["accept_rate"] - 0.5 * r["invalid_rate"]),
            "positive_raw_history": sum(r["raw_efficiency"] > 0 for r in t[:-1]),
            "hard_reverted": m["hard_reverted"],
            "rollback": m["reverted"],
            "parse_ok": m["parse_ok"],
            "raw_efficiency": m["raw_efficiency"],
            "mean_norm_delta": m["mean_norm_delta"],
            "incumbent_score": m["incumbent_score"],
        }


def analyze(paths, out):
    out.mkdir(exist_ok=True, parents=True)
    rows = [record for path in paths for record in ranks(path)]
    updates = [r for r in rows if r["event"] == "update"]
    result = {
        "all_windows": len(rows),
        "updates": len(updates),
        "post_bootstrap_updates": sum(r["window"] > 0 for r in updates),
        "positive_history": sum(r["positive_raw_history"] > 0 for r in updates),
        "rollback": sum(r["rollback"] for r in updates),
        "hard_guard": sum(r["hard_reverted"] for r in updates),
        "fallback": sum(not r["parse_ok"] for r in updates),
        "changed": {
            col: sum(r[col] != r["actual"] for r in updates)
            for col in ("no_decay", "fixed_headroom", "no_hard_guard", "rate_only")
        },
    }
    as_csv(out / "policy_windows.csv", rows)
    write_json(out / "ranking.json", result)
    print(result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--out", type=Path, default=Path("analysis/output"))
    a = p.parse_args()
    analyze(a.runs, a.out)
