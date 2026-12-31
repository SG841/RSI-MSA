"""Paired results of the predeclared five-arm study. Read the scores only after sealing."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np

from audit import close, require
from proposals.attention import study as check_attention
from proposals.holdout import PLAN, jobs, seal
from proposals.probe import study as check_probe
from proposals.quality import analyze as quality
from proposals.study import ARMS, BASE, BRIDGE, FINAL, PRIMARY
from reliability.diagnose import save_table
from reliability.estimates import contrast, counts, summarize
from rsi.config import ROOT, read_json, sha256_file, write_json, write_text

NAMES = {
    "root": "根节点",
    "frozen": "V2 原终点",
    "v2": "V2 复跑",
    "gate": "仅放宽",
    "edit": "仅改提案",
    "v3": "V3",
    "uniform": "随机编辑",
}
CONTRASTS = (
    ("v3", "root"),
    ("v3", "v2"),
    ("v3", "frozen"),
    ("edit", "v2"),
    ("gate", "v2"),
    ("v3", "edit"),
    ("v3", "gate"),
    ("v3", "uniform"),
    ("uniform", "root"),
    ("v2", "root"),
    ("frozen", "root"),
    ("gate", "root"),
    ("edit", "root"),
)


def terminal(run, idx):
    path = run / f"final/{idx:04d}/eval.json"
    ev = read_json(path)
    row = read_json(run / "final_test.json")["results"][str(idx)]
    require(row["eval_sha256"] == sha256_file(path), "final evaluation identity")
    require(
        ev["seeds"] == FINAL and [r["seed"] for r in ev["per_seed"]] == FINAL, "final seed order"
    )
    return dict(
        y=ev["test_labels"],
        groups=ev["test_groups"],
        digest=ev["source_sha256"],
        scores=np.array([r["test_score"] for r in ev["per_seed"]]),
        valid=np.array(ev["scores"]),
        pred=np.array([r["test_pred"] for r in ev["per_seed"]]),
        code=ev["recipe_sha256"],
        idx=idx,
    )


def data_for(root):
    selected = {a: [] for a in ("root", *ARMS, "frozen")}
    ref = None
    rows = []
    for arm, s, run in jobs(root):
        require(read_json(run / "final_test.json")["status"] == "complete", "test completion")
        end_id = read_json(run / "summary.json")["best_id"]
        base = terminal(run, 0)
        end = terminal(run, end_id) if end_id else base
        if ref is None:
            ref = base
        for model in (base, end):
            require(
                all(model[k] == ref[k] for k in ("y", "groups", "digest")),
                "matching MOSI test clips",
            )
        for k in ("pred", "scores", "valid"):
            require(np.array_equal(base[k], ref[k]), "identical baseline " + k)
        require(len(selected[arm]) == s, "matched search seeds")
        if arm == "v2":
            selected["root"].append(base)
        selected[arm].append(end)
        for j, seed in enumerate(FINAL):
            rows.append(
                {
                    "arm": arm,
                    "search": s,
                    "run": run.name,
                    "node": end_id,
                    "training_seed": seed,
                    "batch": "primary" if seed in PRIMARY else "bridge",
                    "base_valid": base["valid"][j],
                    "valid": end["valid"][j],
                    "base_test": base["scores"][j],
                    "test": end["scores"][j],
                    "delta": end["scores"][j] - base["scores"][j],
                }
            )
    require(
        len(ref["y"]) == 686
        and np.count_nonzero(ref["y"]) == 656
        and len(set(ref["groups"])) == 31,
        "official MOSI test split",
    )
    return selected, np.array(ref["y"]), np.array(ref["groups"]), rows


def compare(selected, y, groups, seeds, primary=True, reps=10000):
    idx = [FINAL.index(s) for s in seeds]
    stats = {"seeds": seeds, "scores": {}, "contrasts": {}}
    arrays, matrices = {}, {}
    for arm, models in selected.items():
        p = np.stack([m["pred"][idx] for m in models])
        arrays[arm] = p
        c = counts(y, p, groups)
        matrices[arm] = c
        entry = summarize(y, p, c)
        close(
            [float(m["scores"][idx].mean()) for m in models],
            entry["by_search"],
            "score reconstruction",
        )
        entry.update(
            valid=float(np.mean([m["valid"][idx] for m in models])),
            codes=len({m["code"] for m in models}),
            predictions=len({hashlib.sha256(v.astype("<f8").tobytes()).hexdigest() for v in p}),
        )
        stats["scores"][arm] = entry
    for new, ref in CONTRASTS:
        r = contrast(y, arrays[ref], arrays[new], matrices[ref], matrices[new], primary, reps=reps)
        stats["contrasts"][new + "-" + ref] = r
    if primary:
        # In the shared seed lists, a positive interval alone is insufficient.
        paired = stats["contrasts"]
        stats["stable_vs_root_and_rerun"] = all(paired["v3-" + a]["stable"] for a in ("root", "v2"))
        stats["stable_vs_frozen"] = paired["v3-frozen"]["stable"]
    return stats


def endpoints(selected, y, groups):
    idx = [FINAL.index(s) for s in PRIMARY]
    base = selected["root"][0]
    x = base["pred"][None, idx]
    a = counts(y, x, groups)
    rows = []
    for arm, models in selected.items():
        if arm == "root":
            continue
        for s, m in enumerate(models):
            z = m["pred"][None, idx]
            b = counts(y, z, groups)
            est = contrast(y, x, z, a, b, False)
            delta = (z > 0).astype(int) - (x > 0).astype(int)
            pos = int(delta[:, :, y > 0].sum())
            neg = int(-delta[:, :, y < 0].sum())
            require(pos + neg == est["flips"]["all"]["net"], "sign counts")
            rows.append(
                {
                    "arm": arm,
                    "search": s,
                    "node": m["idx"],
                    "source": m["code"],
                    "valid_delta": float(np.mean(m["valid"][idx] - base["valid"][idx])),
                    "test": float(m["scores"][idx].mean()),
                    "test_delta": est["delta"],
                    "seed_wins": est["training_wins"],
                    "low": est["crossed"][0],
                    "high": est["crossed"][1],
                    "positive_net": pos,
                    "negative_net": neg,
                    "mae_delta": est["mae_delta"],
                    **{
                        part + "_" + k: est["flips"][part][k]
                        for part in ("all", "weak")
                        for k in ("fixed", "broken", "net")
                    },
                }
            )
    return rows


def signed(v):
    return f"{v:+.3f}".replace("-", "−") if abs(v) > 1e-12 else "0.000"


def summary(q, p, b):
    lines = [
        "# 新提案与放宽采纳的配对结果",
        "",
        "S 为非零标签准确率和加权 F1 的均值乘以 100。主比较按六次搜索和二十个新训练种子等权平均。留在根的搜索计零收益。",
        "",
        "| 组别 | 有效 / 180 | 新预测 | 新预测且提分 | 按严格门槛能通过 | 实际采纳 | 选到非根 | 训练 epoch |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for arm in ARMS:
        r = q[arm]
        lines.append(
            f"| {NAMES[arm]} | {r['valid']} | {r['new_predictions']} | {r['new_positive']} | "
            f"{r['strict_local']} | {r['accepted']} | {r['nonroot']}/6 | {r['epochs']:,} |"
        )
    lines += [
        "",
        "新预测指与同一条轨迹中所有更早有效节点的连续输出不同。局部重判固定实际产生的候选，不模拟历史改动。",
        "",
        "| 组别 | 新种子验证 | 测试 S | 对根 Δ | 弱情感准确率 | MAE | 终点预测种数 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for arm, v in p["scores"].items():
        lines.append(
            f"| {NAMES[arm]} | {v['valid']:.3f} | {v['score']:.3f} | "
            f"{signed(v['score'] - p['scores']['root']['score'])} | {v['weak_acc']:.2%} | "
            f"{v['mae']:.3f} | {v['predictions']} |"
        )
    lines += [
        "",
        "## 十三项预定比较",
        "",
        "| 前者减后者 | 测试 Δ | 视频和两类种子 95% 区间 | 仅视频 95% 区间 | 搜索胜次 | 训练种子胜次 | 达标 |",
        "|---|---:|---:|---:|---:|---:|:---:|",
    ]
    for new, ref in CONTRASTS:
        r = p["contrasts"][new + "-" + ref]
        spans = ["[" + ", ".join(map(signed, r[k])) + "]" for k in ("crossed", "video_only")]
        lines.append(
            f"| {NAMES[new]} − {NAMES[ref]} | {signed(r['delta'])} | {spans[0]} | {spans[1]} | "
            f"{r['search_wins']}/6 | {r['training_wins']}/20 | {'是' if r['stable'] else '否'} |"
        )
    lines += [
        "",
        "主要比较是 V3 相对根、V2 复跑及 V2 原终点。其他比较作机制分析，区间未做多重比较校正。",
        "",
        "## 按搜索种子查看测试分差",
        "",
        "| 比较 | 0 | 1 | 2 | 3 | 4 | 5 |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for new, ref in CONTRASTS:
        vals = p["contrasts"][new + "-" + ref]["by_search"]
        lines.append(f"| {NAMES[new]} − {NAMES[ref]} | " + " | ".join(map(signed, vals)) + " |")
    lines += [
        "",
        "## 上一版使用的种子 2000 至 2019",
        "",
        "| 组别 | 测试 S | 相对根 Δ |",
        "|---|---:|---:|",
    ]
    for arm, v in b["scores"].items():
        lines.append(
            f"| {NAMES[arm]} | {v['score']:.3f} | {signed(v['score'] - b['scores']['root']['score'])} |"
        )
    return "\n".join(lines) + "\n"


def analyze(root, out, plan, workers):
    seal(root, plan, workers, check=True)
    q = quality(root, out)
    selected, y, g, rows = data_for(root)
    p = compare(selected, y, g, PRIMARY)
    b = compare(selected, y, g, BRIDGE, primary=False)
    b["frozen_v2_reference"] = read_json(ROOT / "docs/reliability/primary.json")["scores"][
        "robust"
    ]["score"]
    b["frozen_v2_error"] = b["scores"]["frozen"]["score"] - b["frozen_v2_reference"]
    write_json(out / "primary.json", p)
    write_json(out / "bridge.json", b)
    save_table(out / "training_seeds.csv", rows)
    save_table(out / "endpoints.csv", endpoints(selected, y, g))
    check_probe(root, save=out)
    check_attention(root, save=out)
    report = summary(q, p, b)
    write_text(out / "summary.md", report)
    print(report)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", default=BASE, type=Path)
    p.add_argument("--out", type=Path, default=Path("analysis/output/proposals"))
    p.add_argument("--plan", type=Path, default=PLAN)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    analyze(args.root, args.out, args.plan, args.workers)
