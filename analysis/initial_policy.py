"""Match the post-hoc initial-strategy comparison to full, never to the best of several arms."""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import mean

import numpy as np

from analysis.analyze import PALETTE, Results, canvas, save, table
from analysis.paired import paired_counts, test_counts
from audit import audit, require
from rsi.config import write_json, write_text
from scripts.followup import pairs


def summary(r):
    s = r.summary
    return {
        "name": r.name,
        "valid": s["best_score"],
        "fresh_valid": r.final[r.best]["score_mean"],
        "test": r.final[r.best]["test_score_mean"],
        "mae": r.final[r.best]["test_mean"]["mae"],
        "accepted": s["n_accepted"],
        "invalid": s["n_invalid"],
        "repairs": s["n_repairs"],
        "calls": s["llm_usage"]["calls"],
        "epochs": s["completed_epochs"],
        "tokens": s["llm_usage"]["completion_tokens"] + s["llm_usage"]["prompt_tokens"],
        "lineage": r.lineage,
    }


def compare(root, out, demo=False):
    out.mkdir(parents=True, exist_ok=True)
    report = {"pairs": []}
    groups = {"original": [], "guided": []}
    counts = {k: [] for k in (*groups, "baseline")}
    for src, dst in pairs(demo):
        for name in (src, dst):
            audit(root / name)
        a, b = Results(root / src), Results(root / dst)
        common = set(a.cfg) - {"exp_name", "strategy_init"}
        require(
            set(a.cfg) == set(b.cfg) and all(a.cfg[k] == b.cfg[k] for k in common),
            "settings other than the initial strategy differ",
        )
        require(a.nodes[0]["score"] == b.nodes[0]["score"], "different roots")
        f = a.final[0]
        for e in (a.final[a.best], b.final[0], b.final[b.best]):
            for k in ("seeds", "test_groups", "test_labels", "source_sha256"):
                require(e[k] == f[k], "holdout mismatch")
        left, right = summary(a), summary(b)
        report["pairs"].append(
            {
                "seed": a.cfg["seed"],
                "original": left,
                "guided": right,
                "differences": {
                    k: right[k] - left[k] for k in ("valid", "fresh_valid", "test", "mae")
                },
            }
        )
        counts["baseline"].append(test_counts(f))
        for key, run in (("original", a), ("guided", b)):
            groups[key].append(run.curve)
            counts[key].append(test_counts(run.final[run.best]))
    arrays = {key: np.concatenate(x, axis=1) for key, x in counts.items()}
    report["guided_vs_original"] = paired_counts(arrays["original"], arrays["guided"])
    report["guided_vs_baseline"] = paired_counts(arrays["baseline"], arrays["guided"])
    report["mean_difference"] = {
        k: mean(row["differences"][k] for row in report["pairs"])
        for k in ("valid", "fresh_valid", "test", "mae")
    }
    write_json(out / "comparison.json", report)
    fig, ax = canvas(
        "Initial strategy comparison  /  exploratory", "Validation Acc2/F1", "Proposal budget"
    )
    for i, (key, traces) in enumerate(groups.items()):
        line = np.mean(traces, axis=0)
        ax.step(
            range(len(line)),
            line,
            where="post",
            color=PALETTE[i],
            linewidth=2.3,
            linestyle=("-", "--")[i],
            label="Original" if key == "original" else "Explicit inheritance rules",
        )
    ax.margins(x=0.02, y=0.16)
    save(fig, ax, out / "fig_initial_policy.png")
    data = [
        [
            pair["seed"],
            row["name"],
            " → ".join(map(str, row["lineage"])),
            f"{row['accepted']}/{row['invalid']}",
            row["repairs"],
            *(f"{row[k]:.3f}" for k in ("valid", "fresh_valid", "test", "mae")),
        ]
        for pair in report["pairs"]
        for row in (pair["original"], pair["guided"])
    ]
    d = report["guided_vs_original"]
    lines = [
        "# 仅更换初始策略文档的探索性对照",
        "方向来自观察原始组早期失败。各组终点均独立按验证集选择，结果不合并进原四组。",
        table(
            ["种子", "实验", "谱系", "接受/无效", "修复", "原验证", "新验证", "新测试", "测试 MAE"],
            data,
        ),
        "![探索性对照](fig_initial_policy.png)",
        f"更换初始策略后，相对同种子原策略的测试均分变化为 {d['delta']:+.3f} 分。"
        f"在相同的 {d['n_groups']} 个组上配对重采样的 95% 百分位区间为 [{d['low']:+.3f}, {d['high']:+.3f}]。"
        "区间以这批已训练模型为条件。该对照同时改变若干条操作建议，不能单独归因。",
    ]
    write_text(out / "comparison.md", "\n\n".join(lines) + "\n")
    print(out / "comparison.md")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=Path("runs"))
    p.add_argument("--out", type=Path, default=Path("analysis/output/initial_policy"))
    p.add_argument("--demo", action="store_true")
    args = p.parse_args()
    compare(args.root, args.out, args.demo)
