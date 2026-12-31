"""Compute all predeclared contrasts and leave a trace from each value to the run."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from audit import audit, close, require
from reliability.diagnose import analyze as diagnose
from reliability.diagnose import save_table
from reliability.estimates import contrast, counts, summarize
from reliability.holdout import PLAN, complete_roster, seal
from reliability.probe import collect as collect_probe
from reliability.study import ARMS, BRIDGE, DEFAULT_ROOT, FINAL, PRIMARY
from rsi.config import ROOT, read_json, write_json, write_text

COMPARISONS = (
    ("legacy", "root"),
    ("more", "root"),
    ("robust", "root"),
    ("robust", "legacy"),
    ("robust", "more"),
    ("more", "legacy"),
)


def read_final(run):
    summary = read_json(run / "summary.json")
    final = read_json(run / "final_test.json")
    require(final["seeds"] == FINAL, "primary and bridge seeds")
    node = summary["best_id"]
    data = []
    for i in (0, node):
        table = read_json(run / f"final/{i:04d}/eval.json")
        data.append(
            {
                "source": table["source_sha256"],
                "y": np.array(table["test_labels"]),
                "groups": np.array(table["test_groups"]),
                "pred": np.array([r["test_pred"] for r in table["per_seed"]]),
                "valid": np.array(table["scores"]),
                "scores": np.array([r["test_score"] for r in table["per_seed"]]),
            }
        )
    return node, data[0], data[1]


def collect(root):
    origins, selected, individual = None, {k: [] for k in ("root", *ARMS)}, []
    for arm, s, run in complete_roster(root):
        audit(run)
        endpoint, base, best = read_final(run)
        if origins is None:
            origins = base
        for ev in (base, best):
            for key in ("y", "groups", "source"):
                require(np.array_equal(origins[key], ev[key]), f"unpaired {key} in {run.name}")
        for key in ("pred", "valid", "scores"):
            require(np.array_equal(origins[key], base[key]), f"root mismatch {run.name} {key}")
        if arm == "archived":
            selected[arm] = [origins, origins, best]
        else:
            if arm == ARMS[0]:
                selected["root"].append(base)
            selected[arm].append(best)
        for j, t in enumerate(FINAL):
            individual.append(
                {
                    "run": run.name,
                    "arm": arm,
                    "endpoint": endpoint,
                    "search": s,
                    "seed": t,
                    "split": "primary" if t in PRIMARY else "bridge",
                    "root_valid": base["valid"][j],
                    "valid": best["valid"][j],
                    "root_test": base["scores"][j],
                    "test": best["scores"][j],
                    "delta": best["scores"][j] - base["scores"][j],
                }
            )
    y, groups = origins["y"], origins["groups"]
    require(
        len(y) == 686 and (y != 0).sum() == 656 and len(np.unique(groups)) == 31,
        "expected the MOSI holdout",
    )
    return selected, y, groups, individual


def compare(selected, y, groups, seeds, primary):
    index = [FINAL.index(s) for s in seeds]
    results = {"training_seeds": seeds, "scores": {}, "contrasts": {}}
    pred, cells = {}, {}
    for arm, data in selected.items():
        pred[arm] = np.stack([r["pred"][index] for r in data])
        cells[arm] = counts(y, pred[arm], groups)
        summary = summarize(y, pred[arm], cells[arm])
        summary["valid"] = float(np.stack([r["valid"][index] for r in data]).mean())
        summary["valid_by_search"] = [float(r["valid"][index].mean()) for r in data]
        for value, item in zip(summary["by_search"], data, strict=True):
            close(float(item["scores"][index].mean()), value, f"{arm} reconstructed score")
        results["scores"][arm] = summary
    for new, ref in COMPARISONS:
        results["contrasts"][f"{new}-{ref}"] = contrast(
            y, pred[ref], pred[new], cells[ref], cells[new], primary
        )
    # The historical study has three searches, two of which retained the root.
    for new, ref in (("archived", "root"), ("robust", "archived")):
        results["contrasts"][f"{new}-{ref}"] = contrast(
            y, pred[ref][:3], pred[new][:3], cells[ref][:, :3], cells[new][:, :3], False
        )
    if primary:
        results["stable_improvement"] = all(
            results["contrasts"][f"robust-{k}"]["stable"] for k in ("root", "legacy")
        )
    return results


def fmt(v):
    return f"{v:+.3f}".replace("-", "−")


def tables(primary, bridge, guards):
    lines = [
        "# 第二次实验的配对估计",
        "",
        "主结果为六次独立搜索与二十个新训练种子的等权平均。三个历史终点单独列出。",
        "",
        "| 组别 | 采纳 / 拒绝 / 无效 | 非根终点 | 新种子验证 S | 新种子测试 S | 弱情感准确率 | MAE |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, entry in primary["scores"].items():
        n, ratio = "—", "—"
        if arm in guards:
            g = guards[arm]
            n = " / ".join(
                str(g["decisions"].get(k, 0)) for k in ("accepted", "rejected", "invalid")
            )
            ratio = f"{g['endpoint_not_root']} / 6"
        lines.append(
            f"| {arm} | {n} | {ratio} | {entry['valid']:.3f} | {entry['score']:.3f} | "
            f"{entry['weak_acc']:.2%} | {entry['mae']:.3f} |"
        )
    lines += [
        "",
        "分差按前者减后者计算。含 archived 的行只比较对应的前三次搜索。",
        "",
        "| 配对 | Δ | 三维配对 95% 区间 | 仅视频 95% 区间 | 搜索胜次 | 训练种子胜次 | 达到稳定判据 |",
        "|---|---:|---:|---:|---:|---:|:---:|",
    ]
    for key, entry in primary["contrasts"].items():
        intervals = ["[" + ", ".join(map(fmt, entry[k])) + "]" for k in ("crossed", "video_only")]
        stable = ("是" if entry.get("stable") else "否") if "stable" in entry else "—"
        lines.append(
            f"| {key} | {fmt(entry['delta'])} | {intervals[0]} | {intervals[1]} | "
            f"{entry['search_wins']} / {len(entry['by_search'])} | "
            f"{entry['training_wins']} / {len(entry['by_train'])} | {stable} |"
        )
    lines += [
        "",
        "## 逐次搜索的测试分差",
        "",
        "| 搜索种子 | legacy − 根 | more − 根 | robust − 根 | robust − legacy | robust − more |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for i in range(6):
        row = [
            fmt(primary["contrasts"][f"{new}-{ref}"]["by_search"][i])
            for new, ref in COMPARISONS[:5]
        ]
        lines.append(f"| {i} | " + " | ".join(row) + " |")
    lines += [
        "",
        "## 原训练种子 100 至 104 的衔接检查",
        "",
        "| 组别 | 测试 S | 相对根节点 |",
        "|---|---:|---:|",
    ]
    for arm, entry in bridge["scores"].items():
        gain = entry["score"] - bridge["scores"]["root"]["score"]
        lines.append(f"| {arm} | {entry['score']:.3f} | {fmt(gain)} |")
    lines += [
        "",
        "原测试划分已在首版使用。区间据 31 个视频做配对重采样，三维区间还同时重采样搜索种子与训练种子。"
        "两组共用每次抽取的索引。所有统计均使用未舍入数据。",
    ]
    return "\n".join(lines) + "\n"


def analyze(root, out, plan=PLAN, workers=2):
    seal(root, plan, workers, verify=True)
    guards = diagnose(root, out)
    collect_probe(root, out)
    selected, y, groups, individual = collect(root)
    primary = compare(selected, y, groups, PRIMARY, True)
    bridge = compare(selected, y, groups, BRIDGE, False)
    historical_score = read_json(ROOT / "docs/results/cohort.json")["arms"]["full"]["test"]
    bridge["previous_score"] = historical_score
    bridge["historical_error"] = bridge["scores"]["archived"]["score"] - historical_score
    for name, stats in (("primary", primary), ("bridge", bridge)):
        write_json(out / f"{name}.json", stats)
    save_table(out / "final_seeds.csv", individual)
    report = tables(primary, bridge, guards)
    write_text(out / "summary.md", report)
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--out", type=Path, default=Path("analysis/output/reliability"))
    p.add_argument("--plan", type=Path, default=PLAN)
    p.add_argument("--workers", type=int, default=2)
    a = p.parse_args()
    analyze(a.root, a.out, a.plan, a.workers)
