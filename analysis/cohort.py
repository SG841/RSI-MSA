"""Analysis for matched Acc2/F1 experiments. Consumes saved predictions only."""

from __future__ import annotations

import argparse
import csv
import math
from collections import Counter
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from analysis.analyze import INK, PALETTE, Results, canvas, plt, save, table
from analysis.paired import confusion_counts, paired_counts, scores_from_counts, test_counts
from audit import audit
from rsi.config import read_json, write_json, write_text
from scripts.study import ARMS


def condition(run):
    cfg = run.cfg
    if cfg["improver"]["type"] == "random":
        return "random"
    if cfg["improver"]["feedback"] == "score_only":
        return "score_only"
    return "full" if cfg["meta"]["enabled"] else "no_meta"


def validation_counts(ev):
    return confusion_counts(
        ev["valid_labels"], [s["valid_pred"] for s in ev["per_seed"]], ev["valid_groups"]
    )


def deletion_effects(baseline, endpoint):
    """Keep the checkpoints fixed. This is sensitivity to a video's weight, not a refit."""

    def omitted(ev):
        counts = validation_counts(ev)
        return scores_from_counts(counts.sum(axis=0, keepdims=True) - counts).mean(axis=1)

    return (omitted(endpoint) - omitted(baseline)).tolist()


def summarize_run(r):
    s = r.summary
    trials = r.nodes[1:]
    cfg = r.cfg["loop"]
    root, best = r.final[0], r.final[r.best]
    evs = [read_json(r.archive.folder(i) / "eval.json") for i in range(len(r.nodes))]
    sensitivity = []
    for n in trials:
        if n["status"] == "invalid":
            continue
        child = evs[n["id"]]
        parent = evs[n["parent_id"]]
        if len(child["scores"]) >= 2:
            diffs = np.subtract(child["scores"], parent["scores"])
            paired_se = stdev(diffs) / math.sqrt(len(diffs))
            alt = max(cfg["accept_min_delta"], cfg["accept_k"] * paired_se)
            if (n["delta"] > alt) != (n["status"] == "accepted"):
                sensitivity.append(n["id"])
    co = Counter(n["category"] for n in trials)
    return {
        "name": r.name,
        "arm": condition(r),
        "seed": r.cfg["seed"],
        "selected": r.best,
        "lineage": r.lineage,
        "n_trials": len(trials),
        "accepted": s["n_accepted"],
        "rejected": s["n_rejected"],
        "invalid": s["n_invalid"],
        "positive_rejected": sum(n["status"] == "rejected" and n["delta"] > 0 for n in trials),
        "paired_gate_flip_ids": sensitivity,
        "repairs": s["n_repairs"],
        "categories": dict(co),
        "rollbacks": sum(m["reverted"] for m in r.meta if m["event"] == "update"),
        "hard_guards": sum(m["hard_reverted"] for m in r.meta),
        "policy_edits": sum(m["event"] == "update" and m["parse_ok"] for m in r.meta),
        "calls": s["llm_usage"]["calls"],
        "tokens": sum(s["llm_usage"].get(k, 0) for k in ("prompt_tokens", "completion_tokens")),
        "epochs": s["completed_epochs"],
        "wall_seconds": s["wall_time_sec"],
        "search": s["best_score"],
        "search_gain": s["best_score"] - s["baseline_score"],
        "fresh_valid": best["score_mean"],
        "fresh_valid_gain": best["score_mean"] - root["score_mean"],
        "test": best["test_score_mean"],
        "test_gain": best["test_score_mean"] - root["test_score_mean"],
        "test_metrics": best["test_mean"],
        "test_bootstrap": r.interval,
        "leave_one_valid_video_out": deletion_effects(evs[0], evs[r.best]),
    }


def matched(runs):
    first = next((r for r in runs if condition(r) != "random"), runs[0])
    if first.obj != "acc2_f1" or not first.final:
        raise ValueError("Cohort analysis requires completed acc2_f1 final tests")
    arms = {arm: [] for arm in ARMS}
    for r in runs:
        if (
            r.obj != first.obj
            or not r.final
            or any(r.cfg[k] != first.cfg[k] for k in ("eval", "data", "loop", "search_space"))
            or (condition(r) != "random" and r.cfg["llm"] != first.cfg["llm"])
            or (condition(r) == "random" and r.summary["llm_usage"]["calls"] != 0)
            or r.launch["baseline_sha256"] != first.launch["baseline_sha256"]
            or r.launch["strategy_sha256"] != first.launch["strategy_sha256"]
            or r.summary["baseline_score"] != first.summary["baseline_score"]
        ):
            raise ValueError(f"Unmatched search configuration or baseline: {r.name}")
        for key in ("seeds", "test_groups", "test_labels", "source_sha256"):
            if (
                r.final[0][key] != first.final[0][key]
                or r.final[r.best][key] != first.final[0][key]
            ):
                raise ValueError(f"Unpaired test data: {r.name} {key}")
        arms[condition(r)].append(r)
    seeds = sorted({r.cfg["seed"] for r in runs})
    for key, group in arms.items():
        group.sort(key=lambda r: r.cfg["seed"])
        if [r.cfg["seed"] for r in group] != seeds:
            raise ValueError(f"Expected one run of {key} for each search seed")
    return arms


def comparison(arms):
    """Preserve the video, training seed and search-seed pairing across arms."""
    arrays = {}
    intervals = {}
    for name, group in arms.items():
        arrays[name] = np.concatenate([test_counts(r.final[r.best]) for r in group], axis=1)
        roots = np.concatenate([test_counts(r.final[0]) for r in group], axis=1)
        intervals[name] = paired_counts(roots, arrays[name])
    for key in ARMS[1:]:
        intervals["full-" + key] = paired_counts(arrays[key], arrays["full"])
    return intervals


def check_prefix(arms):
    checks = []
    for a, b in zip(arms["full"], arms["no_meta"], strict=True):
        k = min(a.cfg["meta"]["every"], len(a.nodes) - 1)
        snapshots = []
        for i in range(1, k + 1):
            x, y = [read_json(r.archive.folder(i) / "exchanges.json")[0] for r in (a, b)]
            snapshots.append(
                {
                    "node": i,
                    "same_input": all(x[t] == y[t] for t in ("system", "prompt", "seed")),
                    "same_response": x["response"] == y["response"],
                    "same_recipe": a.nodes[i]["artifacts"]["recipe.py"]
                    == b.nodes[i]["artifacts"]["recipe.py"],
                }
            )
        checks.append({"seed": a.cfg["seed"], "prefix": snapshots})
    return checks


def plot_group(arms, records, intervals, out):
    fig, ax = canvas(
        "Mean best validation score across searches", "Acc2/F1  (points)", "Proposal budget"
    )
    for i, (arm, group) in enumerate(arms.items()):
        avg = np.mean([r.curve for r in group], axis=0)
        ax.step(
            np.arange(len(avg)),
            avg,
            where="post",
            color=PALETTE[i],
            lw=2.2,
            linestyle=("-", "--", "-.", ":")[i],
            label=arm,
        )
        ax.plot(len(avg) - 1, avg[-1], ".", color=PALETTE[i], ms=8)
    ax.margins(x=0.02, y=0.15)
    save(fig, ax, out / "fig_mean_trajectory.png")
    fig, ax = plt.subplots(figsize=(9.4, 4.4), layout="constrained")
    ax.axvline(0, color="#8194A3", lw=1, ls=":")
    ax.set_title(
        "Change from baseline by evaluation stage",
        loc="left",
        color=INK,
        pad=12,
        fontweight="bold",
        fontsize=15,
    )
    for j, key in enumerate(ARMS):
        rows = [x for x in records if x["arm"] == key]
        interval = intervals[key]
        for k, (quantity, title, marker) in enumerate(
            (
                ("search_gain", "Search validation", "o"),
                ("fresh_valid_gain", "Fresh validation", "s"),
                ("test_gain", "Fresh test · 95% video interval", "D"),
            )
        ):
            value = mean(x[quantity] for x in rows)
            y = 3 - j + 0.2 * (1 - k)
            color = PALETTE[k]
            if k == 2:
                ax.hlines(y, interval["low"], interval["high"], color=color, lw=1.8)
            ax.plot(value, y, marker, ms=6.5, color=color, label=title if j == 0 else None)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.xaxis.grid(True, color="#DFE6EE", lw=0.9)
    ax.set_yticks(range(4), ARMS[::-1])
    ax.set_ylim(-0.5, 3.5)
    ax.tick_params(length=0, pad=8, labelcolor=INK)
    ax.set_xlabel("Acc2/F1 difference  (points)", labelpad=6, color=INK)
    save(fig, ax, out / "fig_transfer.png")


def cohort(paths, out):
    out.mkdir(exist_ok=True, parents=True)
    for path in paths:
        audit(path)
    runs = [Results(p) for p in paths]
    arms = matched(runs)
    records = [summarize_run(r) for group in arms.values() for r in group]
    intervals = comparison(arms)
    details = {
        "arms": {},
        "paired": intervals,
        "runs": records,
        "prefix_checks": check_prefix(arms),
    }
    root = runs[0].final[0]
    details["baseline"] = {
        "search": runs[0].summary["baseline_score"],
        "fresh_valid": root["score_mean"],
        "test": root["test_score_mean"],
        "test_metrics": root["test_mean"],
    }
    for arm in ARMS:
        rows = [item for item in records if item["arm"] == arm]
        avgs = {
            k: mean(x[k] for x in rows)
            for k in (
                "search",
                "search_gain",
                "fresh_valid",
                "fresh_valid_gain",
                "test",
                "test_gain",
            )
        }
        totals = {
            k: sum(x[k] for x in rows)
            for k in (
                "accepted",
                "rejected",
                "invalid",
                "positive_rejected",
                "repairs",
                "calls",
                "tokens",
                "epochs",
                "wall_seconds",
                "hard_guards",
                "rollbacks",
                "policy_edits",
            )
        }
        details["arms"][arm] = (
            avgs
            | totals
            | {
                "test_metrics": {
                    k: mean(x["test_metrics"][k] for x in rows) for k in root["test_mean"]
                },
                "gate_flips": sum(len(x["paired_gate_flip_ids"]) for x in rows),
            }
        )
    write_json(out / "cohort.json", details)
    with (out / "runs.csv").open("w", newline="", encoding="utf-8-sig") as f:
        cols = [k for k, v in records[0].items() if not isinstance(v, (dict, list))]
        writer = csv.DictWriter(f, lineterminator="\n", fieldnames=cols, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)
    plot_group(arms, records, intervals, out)
    lines = ["# 多次搜索的配对比较", "所有预定搜索种子等权。每个重复独立按验证集选择终点。"]
    if runs[0].launch["dataset_kind"] == "synthetic" or runs[0].cfg["llm"]["provider"] == "mock":
        lines.append("**流程测试数据，不能用于真实模型结论。**")
    lines.append(
        table(
            [
                "组别",
                "原验证 Δ",
                "新验证 Δ",
                "新测试 Δ",
                "测试 95% 区间",
                "收 / 拒 / 无效",
                "修复",
                "调用",
                "完成 epoch",
            ],
            [
                [
                    key,
                    *[f"{x[k]:+.3f}" for k in ("search_gain", "fresh_valid_gain", "test_gain")],
                    f"[{intervals[key]['low']:+.3f}, {intervals[key]['high']:+.3f}]",
                    f"{x['accepted']} / {x['rejected']} / {x['invalid']}",
                    x["repairs"],
                    x["calls"],
                    x["epochs"],
                ]
                for key, x in details["arms"].items()
            ],
        )
    )
    lines += [
        "![验证轨迹](fig_mean_trajectory.png)",
        "![迁移](fig_transfer.png)",
        "测试差值按视频整组配对重采样 10,000 次，数字以当前已训练的模型为条件。没有重复抽取训练种子或重新搜索。",
        "## 逐次搜索",
    ]
    lines.append(
        table(
            [
                "组别",
                "搜索种子",
                "谱系",
                "原验证",
                "新验证",
                "新测试",
                "新测试差",
                "验证集删一组后的增益范围",
            ],
            [
                [
                    x["arm"],
                    x["seed"],
                    " → ".join(map(str, x["lineage"])),
                    *(f"{x[k]:.3f}" for k in ("search", "fresh_valid", "test")),
                    f"{x['test_gain']:+.3f}",
                    f"{min(x['leave_one_valid_video_out']):+.3f} ~ {max(x['leave_one_valid_video_out']):+.3f}",
                ]
                for x in records
            ],
        )
    )
    lines.append("删组分析保持原检查点不变，仅检查个别视频对验证分差的影响。")
    write_text(out / "cohort.md", "\n\n".join(lines) + "\n")
    return details


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--out", type=Path, default=Path("analysis/output"))
    args = p.parse_args()
    cohort(args.runs, args.out)
    print(args.out / "cohort.md")
