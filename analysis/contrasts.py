"""Secondary checks of policy behavior and gate sensitivity. No holdout reads."""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
from statistics import mean, median

from analysis.analyze import GREEN, INK, RED, plt
from analysis.seed_sensitivity import sensitivity
from rsi.config import load_config, read_json, write_json
from scripts.policy_probe import probe


def as_csv(path, records):
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, lineterminator="\n", fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def plot(rows, edges, out):
    from matplotlib.patches import Rectangle

    fig, (left, right) = plt.subplots(
        1, 2, figsize=(10.9, 4.05), layout="constrained", width_ratios=[1.24, 1]
    )
    for ax, title in (
        (left, "Policy swap at a fixed parent"),
        (right, "Fresh three-seed decisions"),
    ):
        ax.spines[:].set_visible(False)
        ax.set_title(title, loc="left", color=INK, pad=14, fontsize=12, fontweight="bold")
        ax.tick_params(length=0, pad=7, labelcolor=INK)
    versions = sorted({r["version"] for r in rows})
    seeds = sorted({r["seed"] for r in rows})
    left.set_xlim(-0.5, len(versions) - 0.5)
    left.set_ylim(len(seeds) - 0.5, -0.5)
    left.set_yticks(range(len(seeds)), [f"Seed {i}" for i in seeds], fontsize=9)
    left.set_xticks(
        range(len(versions)),
        [f"v{i}\n#{next(r['id'] for r in rows if r['version'] == i)}" for i in versions],
        fontsize=9,
    )
    for r in rows:
        x = versions.index(r["version"])
        y = seeds.index(r["seed"])
        gain = r["paired_gain"]
        if gain is None:
            who = "v0" if r["initial_status"] == "invalid" else "live"
            if r["initial_status"] == r["current_status"] == "invalid":
                who = "both"
            label, tint, color = who + " ×", "#E9EDF1", "#506173"
        elif abs(gain) < 1e-10:
            label, tint, color = "0.00", "#F1F4F7", INK
        elif gain > 0:
            label, tint, color = f"{gain:+.2f}", "#DDF2EB", "#0C5B4C"
        else:
            label, tint, color = f"{gain:+.2f}", "#F9E5DE", "#963D2B"
        left.add_patch(Rectangle((x - 0.48, y - 0.48), 0.96, 0.96, color=tint, lw=0))
        left.text(
            x, y, label, color=color, ha="center", va="center", fontsize=10, fontweight="bold"
        )
    left.set_xlabel("Active policy − v0  (points)     ×  invalid arm", fontsize=9, color=INK)
    right.grid(axis="y", linewidth=0.7, color="#DEE7ED")
    right.set_axisbelow(True)
    right.axhline(0, color="#718392", lw=1)
    right.margins(y=0.16)
    for j, edge in enumerate(edges):
        for k, r in enumerate(edge["blocks"]):
            right.scatter(
                j + (k - 3.5) * 0.062,
                r["delta"] - r["threshold"],
                s=27,
                color=GREEN if r["status"] == "accepted" else RED,
                marker="o" if r["status"] == "accepted" else "x",
            )
    right.set_xticks(
        range(len(edges)),
        [f"{r['run']}\n{r['n_accepted']}/8" for r in edges],
        fontsize=9,
    )
    right.set_ylabel("Gain − acceptance threshold  (points)", color=INK)
    right.set_xlabel("Eight disjoint seed blocks per edge", fontsize=9, color=INK)
    fig.savefig(out / "fig_contrasts.png", dpi=175, bbox_inches="tight")
    plt.close(fig)


def summarize(policy_runs, stress_runs, out):
    out.mkdir(exist_ok=True, parents=True)
    rows = []
    for run in policy_runs:
        pairs = probe(run, run.parent / "_policy" / run.name, verify=True)
        for pair in pairs:
            line = {k: v for k, v in pair.items() if k not in ("current", "initial")}
            line["seed"] = load_config(run / "config.yaml")["seed"]
            where = f"nodes/{pair['id']:04d}/exchanges.json"
            original = read_json(run / where)
            branches = run.parent / "_policy" / run.name
            current = read_json(branches / "current" / where)
            initial = read_json(branches / "initial" / where)
            line["proposal_seed"] = original[0]["seed"]
            line["original_repair_seed"] = original[1]["seed"] if len(original) > 1 else None
            line["replay_repair_seed"] = current[1]["seed"] if len(current) > 1 else None
            line["same_first_response"] = original[0]["response"] == current[0]["response"]
            line["strategy_text_changed"] = current[0]["prompt"] != initial[0]["prompt"]
            line["response_changed"] = current[0]["response"] != initial[0]["response"]
            for arm in ("current", "initial"):
                line.update({f"{arm}_{k}": v for k, v in pair[arm].items()})
            rows.append(line)
    gains = [r["paired_gain"] for r in rows if r["paired_gain"] is not None]
    exact = [
        r["paired_gain"] for r in rows if r["original_reproduced"] and r["paired_gain"] is not None
    ]
    stats = {
        "valid_exact_replays": len(exact),
        "wins_exact_replays": sum(v > 0 for v in exact),
        "mean_gain_exact_replays": mean(exact) if exact else None,
        "median_gain_exact_replays": median(exact) if exact else None,
        "trials": len(rows),
        "valid_pairs": len(gains),
        "same_first_response": sum(r["same_first_response"] for r in rows),
        "strategy_text_changed": sum(r["strategy_text_changed"] for r in rows),
        "response_changed": sum(r["response_changed"] for r in rows),
        "repair_seed_changed": sum(
            r["original_repair_seed"] != r["replay_repair_seed"] for r in rows
        ),
        "raw_code_reproduced": sum(r["original_reproduced"] for r in rows),
        "ast_reproduced": sum(r["original_ast_equal"] is True for r in rows),
        "ast_different": sum(r["ast_changed"] is True for r in rows),
        "parseable_asts": sum(r["ast_changed"] is not None for r in rows),
        "mean_gain": mean(gains) if gains else None,
        "median_gain": median(gains) if gains else None,
        "wins": sum(v > 0 for v in gains),
        "losses": sum(v < 0 for v in gains),
        "ties": sum(v == 0 for v in gains),
    }
    for arm in ("current", "initial"):
        for k in ("accepted", "invalid"):
            stats[f"{arm}_{k}"] = sum(r[arm + "_status"] == k for r in rows)
        for k in ("calls", "epochs", "tokens"):
            stats[f"{arm}_{k}"] = sum(r[arm + "_" + k] for r in rows)
    edges = [
        sensitivity(run, run.parent / "_sensitivity" / run.name, verify=True) for run in stress_runs
    ]
    if rows:
        as_csv(out / "policy_pairs.csv", rows)
    if edges:
        as_csv(
            out / "marginal_edges.csv",
            [
                {k: v for k, v in edge.items() if k not in ("deltas", "blocks", "artifacts")}
                for edge in edges
            ],
        )
    write_json(out / "contrasts.json", {"policy": stats, "edges": edges})
    if rows and edges:
        plot(rows, edges, out)
    print(stats)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--policy", nargs="+", required=True, type=Path)
    ap.add_argument("--sensitivity", nargs="*", default=[], type=Path)
    ap.add_argument("--out", type=Path, default=Path("analysis/output"))
    args = ap.parse_args()
    summarize(args.policy, args.sensitivity, args.out)
