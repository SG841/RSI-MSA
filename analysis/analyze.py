"""Generate local figures, summary tables and paired estimates from sealed run logs."""

from __future__ import annotations

import argparse
import os
import sys
import tempfile
from collections import Counter
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "rsi-msa-matplotlib"))
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.paired import paired_bootstrap
from rsi.archive import Archive, read_lines
from rsi.config import load_config, read_json, sha256_file, write_json, write_text

PALETTE = ("#1859AD", "#A44F10", "#147C70", "#79469C", "#506988", "#C74160")
INK = "#1E3245"
GREEN = "#108565"
RED = "#C53843"


class Results:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.name = self.folder.name
        self.cfg = load_config(self.folder / "config.yaml")
        self.summary = read_json(self.folder / "summary.json")
        if self.summary["status"] != "complete":
            raise ValueError(f"Incomplete search: {self.name}")
        for key, digest in self.summary["sealed"].items():
            if sha256_file(self.folder / key) != digest:
                raise ValueError(f"Changed artifact: {key}")
        self.launch = read_json(self.folder / "launch.json")
        self.archive = Archive(folder)
        self.nodes = self.archive.nodes
        self.meta = read_lines(self.folder / "strategies/strategy_log.jsonl")
        self.final = {}
        final = self.folder / "final_test.json"
        if final.exists():
            result = read_json(final)
            if result["status"] != "complete":
                raise ValueError(f"Incomplete final test: {self.name}")
            for key, row in result["results"].items():
                path = self.folder / f"final/{int(key):04d}/eval.json"
                if row["eval_sha256"] != sha256_file(path):
                    raise ValueError(f"Changed final evaluation {path}")
                self.final[int(key)] = read_json(path)
        self.best = self.summary["best_id"]
        self.lineage = self.summary["best_lineage"]
        self.obj = self.cfg["eval"]["objective"]
        self.curve = np.maximum.accumulate(
            [n["score"] if n["status"] == "accepted" else -np.inf for n in self.nodes]
        )
        self.interval = (
            paired_bootstrap(self.final[0], self.final[self.best])
            if self.best in self.final and self.obj == "acc2_f1"
            else None
        )


def canvas(title, ylabel, xlabel):
    fig, ax = plt.subplots(figsize=(9.4, 4.7), layout="constrained")
    ax.set_title(title, loc="left", fontsize=15, fontweight="bold", color=INK, pad=14)
    ax.set_xlabel(xlabel, labelpad=8, color=INK)
    ax.set_ylabel(ylabel, labelpad=8, color=INK)
    ax.tick_params(length=0, pad=6, labelcolor=INK)
    ax.spines[:].set_visible(False)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color="#DCE5EB", linewidth=0.8)
    ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=15))
    ax.yaxis.get_major_formatter().set_useOffset(False)
    return fig, ax


def save(fig, ax, out):
    ax.legend(
        frameon=False,
        ncols=4,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.18),
        fontsize=9,
        labelcolor=INK,
        handlelength=1.8,
        columnspacing=1.4,
    )
    fig.savefig(out, dpi=165, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def trajectory(r, out):
    fig, ax = canvas(f"{r.name}  /  Validation trajectory", r.obj + "  (points)", "Proposal")
    base = r.curve[0]
    floor = min(n["score"] for n in r.nodes if n["score"] is not None)
    span = max(1, r.curve[-1] - floor)
    low = floor - 0.08 * span
    ax.axhline(base, color="#556477", ls="--", lw=1, label="Baseline")
    ax.step(
        np.arange(len(r.curve)),
        r.curve,
        where="post",
        color=PALETTE[0],
        lw=2.3,
        label="Best accepted",
    )
    for status, marker, color in [
        ("accepted", "o", GREEN),
        ("rejected", "o", "#86929D"),
        ("invalid", "x", RED),
    ]:
        nodes = [n for n in r.nodes[1:] if n["status"] == status]
        if not nodes:
            continue
        ax.scatter(
            [n["id"] for n in nodes],
            [low if n["score"] is None else n["score"] for n in nodes],
            marker=marker,
            s=49 if status == "accepted" else 31,
            c=color,
            zorder=4,
            label=status.capitalize() if status != "invalid" else "Invalid (no score)",
        )
    used = set()
    for m in r.meta:
        if m["event"] != "update":
            continue
        reverted = m["reverted"]
        label = "Rollback + edit" if reverted else "Policy edit"
        ax.axvline(
            m["last"] + 0.5,
            ls=":",
            lw=1.6,
            color=RED if reverted else "#8960B0",
            label=label if label not in used else None,
        )
        used.add(label)
    ax.set_xlim(-0.5, max(len(r.curve) - 0.5, 1))
    ax.margins(y=0.13)
    save(fig, ax, out / f"fig_{r.name}_trajectory.png")


def compare(runs, out):
    fig, ax = canvas(
        "Best accepted validation score", runs[0].obj + "  (points)", "Proposal budget"
    )
    for i, r in enumerate(runs):
        ax.step(
            np.arange(len(r.curve)),
            r.curve,
            where="post",
            color=PALETTE[i % len(PALETTE)],
            lw=2.2,
            linestyle=("-", "--", "-.", ":")[i % 4],
            label=r.name,
        )
        ax.plot(len(r.curve) - 1, r.curve[-1], ".", color=PALETTE[i % len(PALETTE)], ms=8)
    ax.margins(x=0.03, y=0.16)
    save(fig, ax, out / "fig_compare.png")


def lineage_plot(r, out):
    if not r.final:
        return
    fig, ax = canvas(
        f"{r.name}  /  Transfer along the selected lineage", r.obj + "  (points)", "Node on lineage"
    )
    x = np.arange(len(r.lineage))
    available = [(pos, r.final[i]) for pos, i in enumerate(r.lineage) if i in r.final]
    ax.plot(
        x,
        [r.nodes[i]["score"] for i in r.lineage],
        "o-",
        lw=2,
        color=PALETTE[0],
        label="Validation · search seeds",
    )
    idx = [k for k, _ in available]
    ax.plot(
        idx,
        [ev["score_mean"] for _, ev in available],
        "s--",
        lw=2,
        color=PALETTE[2],
        label="Validation · fresh seeds",
    )
    ax.errorbar(
        idx,
        [ev["test_score_mean"] for _, ev in available],
        yerr=[ev["test_score_std"] for _, ev in available],
        color=PALETTE[1],
        fmt="D-",
        lw=2,
        capsize=4,
        label="Test · fresh seeds ± SD",
    )
    ax.set_xticks(x, [f"#{i}" for i in r.lineage])
    ax.margins(x=0.11, y=0.12)
    save(fig, ax, out / f"fig_{r.name}_lineage_test.png")


def table(header, rows):
    def line(row):
        return "| " + " | ".join(str(s).replace("|", r"\|").replace("\n", " ") for s in row) + " |"

    return "\n".join([line(header), line(["---"] * len(header)), *(line(row) for row in rows)])


def render(runs, out):
    lines = [
        "# RSI-MSA 实验记录",
        "主指标为 `" + runs[0].obj + "`，数值越大越好。曲线仅更新已接受节点，计数不含根。",
    ]
    if len({len(r.nodes) for r in runs}) != 1:
        lines.append("**各组预算不同，仅供流程核验。**")
    if any(r.launch["dataset_kind"] == "synthetic" for r in runs):
        lines.append("**使用合成数据，分数不能外推到真实 MOSI 任务。**")
    if any(r.cfg["improver"]["type"] == "llm" and r.cfg["llm"]["provider"] == "mock" for r in runs):
        lines.append("**含 Mock 提案，仅用于检查程序控制流。**")
    rows = []
    details = {}
    for r in runs:
        trajectory(r, out)
        lineage_plot(r, out)
        s = r.summary
        rows.append(
            [
                r.name,
                r.launch["dataset_kind"],
                len(r.nodes) - 1,
                f"{r.curve[0]:.3f}",
                f"#{r.best}",
                f"{r.curve[-1]:.3f}",
                f"{r.curve[-1] - r.curve[0]:+.3f}",
                f"{s['n_accepted']}/{s['n_rejected']}/{s['n_invalid']}",
                s["n_repairs"],
                s["llm_usage"]["calls"],
                s["completed_epochs"],
            ]
        )
        details[r.name] = {"curve": r.curve.tolist(), "paired_test": r.interval}
    lines += [
        table(
            [
                "实验",
                "数据",
                "轮次",
                "起点",
                "所选",
                "验证分",
                "变化",
                "收/拒/无效",
                "修复",
                "调用",
                "完成 epoch",
            ],
            rows,
        ),
        "![比较](fig_compare.png)",
    ]
    for r in runs:
        lines += [f"## {r.name}", f"![验证轨迹](fig_{r.name}_trajectory.png)", "### 最优谱系"]
        rows = []
        for i in r.lineage:
            n = r.nodes[i]
            rows.append(
                [
                    i,
                    n["parent_id"] if i else "—",
                    n["strategy_version"],
                    n["category"],
                    f"{n['score']:.3f}",
                    f"{n['delta']:+.3f}" if i else "—",
                    f"{n['threshold']:.3f}" if i else "—",
                    n["change_summary"],
                ]
            )
        lines.append(
            table(["节点", "父", "策略", "类别", "验证分", "增量", "门槛", "提案自述"], rows)
        )
        if r.final:
            lines += ["### 新种子重训", f"![迁移](fig_{r.name}_lineage_test.png)"]
            rows = []
            for i, ev in r.final.items():
                rows.append(
                    [
                        i,
                        f"{ev['score_mean']:.3f}",
                        f"{ev['test_score_mean']:.3f} ± {ev['test_score_std']:.3f}",
                        *(
                            f"{ev['test_mean'][k]:.4f}"
                            for k in ("acc2_non0", "f1_non0", "mae", "corr", "acc7")
                        ),
                    ]
                )
            lines.append(
                table(
                    [
                        "节点",
                        "验证分",
                        "测试分 ± 总体标准差",
                        "Acc2",
                        "F1",
                        "MAE",
                        "相关系数",
                        "Acc7",
                    ],
                    rows,
                )
            )
            if r.interval:
                b = r.interval
                lines.append(
                    f"终点相对根节点的测试分差为 **{b['delta']:+.3f}**。按 {b['n_groups']} 个组配对重采样"
                    f" {b['reps']} 次，95% 百分位区间为 [{b['low']:+.3f}, {b['high']:+.3f}]。"
                    "区间以当前已训练模型为条件，未重做搜索。"
                )
        counts = Counter((n["category"], n["status"]) for n in r.nodes[1:])
        rows = [
            [cat, *(counts[(cat, key)] for key in ("accepted", "rejected", "invalid"))]
            for cat in sorted({k[0] for k in counts})
        ]
        lines += ["### 改动类别", table(["类别", "接受", "拒绝", "无效"], rows)]
        if r.meta:
            lines.append("### 策略演化")
            rows = []
            for m in r.meta:
                rows.append(
                    [
                        f"{m['first']}–{m['last']}",
                        m["version"],
                        m["base_version"] if m["version"] else "—",
                        f"{m['accept_rate']:.2f}",
                        f"{m['invalid_rate']:.2f}",
                        f"{m['mean_norm_delta']:+.3f}",
                        f"{m['raw_efficiency']:+.3f}",
                        f"{m['incumbent_score']:+.3f}",
                        m["hard_reverted"],
                        m["incumbent"],
                        m["reverted"],
                        m["event"],
                    ]
                )
            lines.append(
                table(
                    [
                        "轮次",
                        "策略",
                        "基底",
                        "接受率",
                        "无效率",
                        "mean_norm_delta",
                        "raw_efficiency",
                        "入选基底 decayed_score",
                        "hard_reverted",
                        "入选",
                        "回退",
                        "动作",
                    ],
                    rows,
                )
            )
            lines.append(
                "最后完整窗口仅评估，未写入未使用的新版本。不足一个窗口的尾部不参与回退判决。"
            )
    write_text(out / "report.md", "\n\n".join(lines) + "\n")
    write_json(out / "estimates.json", details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", default=Path("analysis/output"), type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    runs = [Results(p) for p in args.runs]
    if len({r.name for r in runs}) != len(runs):
        raise ValueError("Experiment names must be distinct")
    if len({(r.obj, r.launch["dataset_sha256"]) for r in runs}) != 1:
        raise ValueError("Cannot compare different datasets or objectives")
    compare(runs, args.out)
    render(runs, args.out)
    print(args.out / "report.md")


if __name__ == "__main__":
    main()
