"""Post-hoc sensitivity checks on locked predictions. No selection, training or gate updates."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from analysis.paired import scores_from_counts
from proposals.results import CONTRASTS, NAMES, data_for
from proposals.study import BASE, BRIDGE, FINAL, PRIMARY
from reliability.estimates import counts
from rsi.config import read_json, write_json, write_text
from scripts.check_reliability_scores import accuracy_f1


def profile(y, groups, predictions):
    """Compute scores after removing each complete video. Never average video-level F1."""
    cells = counts(y, predictions, groups)
    full = cells.sum(axis=0)
    scores = scores_from_counts(full)
    drop = scores_from_counts(full - cells)
    # Independently zero the corresponding clips, including all segments of a video together.
    nz = y != 0
    masks = (np.unique(groups)[:, None] != groups[None, nz]).astype(float)
    if not np.all(masks.sum(axis=1)):
        raise ValueError("Need nonzero examples after each video deletion")
    sign = predictions[:, :, nz].reshape(scores.size, -1) > 0
    direct = accuracy_f1(sign, y[nz] > 0, masks)
    np.testing.assert_allclose(drop, direct.reshape(drop.shape), rtol=0, atol=1e-11)
    # A repeated endpoint contributes once to this descriptive, unpaired alternative.
    _, first = np.unique(predictions, axis=0, return_index=True)
    return dict(
        scores=scores,
        drop_video=drop.mean(axis=(1, 2)),
        distinct=len(first),
        equal_score=float(scores[first].mean()),
    )


def deleted(values):
    if len(values) < 2:
        raise ValueError("Deleting a singleton would leave no observations")
    return [(values.sum() - v).item() / (len(values) - 1) for v in values]


def difference(a, b):
    pairs = a["scores"] - b["scores"]
    wins, losses = int((pairs > 1e-10).sum()), int((pairs < -1e-10).sum())
    return {
        "delta": float(pairs.mean()),
        "wins": wins,
        "ties": pairs.size - wins - losses,
        "losses": losses,
        "drop_video": (a["drop_video"] - b["drop_video"]).tolist(),
        "drop_search": deleted(pairs.mean(axis=1)),
        "drop_train": deleted(pairs.mean(axis=0)),
        "equal_distinct_delta": a["equal_score"] - b["equal_score"],
    }


def panel(selected, y, groups, seeds, expected):
    idx = [FINAL.index(s) for s in seeds]
    profiles = {}
    for arm, rows in selected.items():
        predictions = np.stack([r["pred"][idx] for r in rows])
        p = profile(y, groups, predictions)
        np.testing.assert_allclose(
            p["scores"], [r["scores"][idx] for r in rows], rtol=0, atol=1e-11
        )
        if p["distinct"] != expected["scores"][arm]["predictions"]:
            raise ValueError(f"Endpoint count disagreement for {arm}")
        profiles[arm] = p
    result = {
        "videos": np.unique(groups).tolist(),
        "searches": list(range(len(selected["root"]))),
        "training": seeds,
        "distinct": {a: p["distinct"] for a, p in profiles.items()},
        "equal_scores": {a: p["equal_score"] for a, p in profiles.items()},
        "comparisons": {},
    }
    for a, b in CONTRASTS:
        key = a + "-" + b
        d = difference(profiles[a], profiles[b])
        np.testing.assert_allclose(
            d["delta"], expected["contrasts"][key]["delta"], rtol=0, atol=1e-11
        )
        result["comparisons"][key] = d
    return result


def summary(results):
    def interval(v):
        return f"[{min(v):+.3f}, {max(v):+.3f}]".replace("-", "−")

    lines = [
        "# 测试分差对单个视频、单次搜索和单个训练种子的敏感性",
        "",
        "这是查看主结果后补做的描述性检查。仅使用封存终点的预测，完整保留原判据、比较和选点。",
        "主要结论仍以[预先约定的配对结果](summary.md)为准。",
        "",
        "- 胜、平、负按 6 次搜索与 20 个训练种子的 120 个配对逐一统计，分差绝对值不超过 1e−10 计平。"
        "这些配对共享模型和视频，不能视为 120 次独立试验。",
        "- 每次从两组同时删除一个视频的全部片段，在剩余片段上重算准确率与加权 F1。"
        "另分别删除一次搜索或一个训练种子。三列均给出各次删除后平均分差的最小值和最大值，"
        "不代表置信区间。删后均为正也不能推断在每个视频上都提高。",
        "- 最后一列在每组内部将全部训练种子、全部片段的连续预测完全相同的终点只计一次，"
        "再比较两组均分。这样改变了模型权重，不能解释为按搜索种子配对的效果。",
        "",
        "完整结果见[逐次删除后的分差](influence.json)。数组顺序对应各批次的 `videos`、`searches`、`training`。",
    ]
    for key, label in (
        ("primary", "新训练种子 4000 至 4019"),
        ("bridge", "原训练种子 2000 至 2019"),
    ):
        lines.extend(
            [
                "",
                "## " + label,
                "",
                "| 前者减后者 | 原均差 | 胜 / 平 / 负 | 去掉一个视频 | 去掉一次搜索 | 去掉一个训练种子 | 各组不同终点等权 |",
                "|---|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for a, b in CONTRASTS:
            r = results[key]["comparisons"][a + "-" + b]
            row = (
                f"| {NAMES[a]} − {NAMES[b]} | {r['delta']:+.3f} | "
                f"{r['wins']} / {r['ties']} / {r['losses']} | {interval(r['drop_video'])} | "
                f"{interval(r['drop_search'])} | {interval(r['drop_train'])} | "
                f"{r['equal_distinct_delta']:+.3f} |"
            )
            lines.append(row.replace("-", "−"))
    return "\n".join(lines) + "\n"


def run(root, out):
    selected, y, groups, _ = data_for(root)
    results = {
        key: panel(selected, y, groups, seeds, read_json(out / f"{key}.json"))
        for key, seeds in (("primary", PRIMARY), ("bridge", BRIDGE))
    }
    write_json(out / "influence.json", results)
    write_text(out / "influence.md", summary(results))
    print("Checked one-at-a-time deletions for both panels against direct clip weighting.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=BASE, type=Path)
    parser.add_argument("--out", type=Path, default=Path("analysis/output/proposals"))
    args = parser.parse_args()
    run(args.root, args.out)
