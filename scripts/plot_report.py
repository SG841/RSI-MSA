"""Draw the two-panel, print-size figure from the archived paired estimates."""

import json
from pathlib import Path

DOCS = Path(__file__).resolve().parents[1] / "docs"
ARMS = ("full", "score_only", "no_meta", "random")
NAMES = ("完整反馈", "仅分数", "固定策略", "随机抽参")
BLUE, TEAL, INK = "#23446c", "#04746e", "#142639"


def signed(value):
    return f"{value:+.3f}".replace("-", "−")


def draw(results):
    lines = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="940" height="262" viewBox="0 0 940 262">',
        "<title>各组搜索验证、新种子验证及独立测试相对根节点的分差</title>",
        '<g font-family="Liberation Serif, LocalCJK, Noto Serif CJK SC, serif" font-size="17">',
    ]
    add = lines.append

    def label(x, y, text, anchor="middle", color=INK, weight=400):
        add(
            f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="{color}" '
            f'font-weight="{weight}">{text}</text>'
        )

    def line(x, y, x2, y2, color, width=1):
        add(
            f'<path d="M{x:.2f} {y:.2f}L{x2:.2f} {y2:.2f}" stroke="{color}" '
            f'stroke-width="{width}"/>'
        )

    def circle(x, y):
        add(f'<circle cx="{x:.2f}" cy="{y}" r="6.4" fill="{BLUE}"/>')

    def diamond(x, y):
        add(f'<path d="M{x:.2f} {y - 8}l8 8-8 8-8-8z" fill="{TEAL}"/>')

    label(222, 20, "（a）验证分差", color=BLUE, weight=700)
    label(651, 20, "（b）测试分差与视频配对区间", color=BLUE, weight=700)
    circle(104, 46)
    label(119, 52, "原训练种子", "start")
    diamond(245, 46)
    label(261, 52, "新训练种子", "start")
    label(554, 52, "相对根节点的分差（分）")
    label(823, 52, "均值及 95% 区间")
    line(383, 3, 383, 256, "#bbc6ce")
    for i in range(4):
        x = 95 + 75 * i
        line(x, 66, x, 228, "#ccd3db")
        label(x, 250, f"{i / 10:.1f}")
    for i in range(-2, 3):
        x = 554 + 73 * i
        line(x, 66, x, 228, "#778694" if i == 0 else "#ccd3db", 2 if i == 0 else 1)
        label(x, 250, f"{i * 0.4:.1f}".replace("-", "−") if i else "0")
    line(95, 228, 360, 228, INK, 1.5)
    line(408, 228, 700, 228, INK, 1.5)
    for i, arm in enumerate(ARMS):
        run, paired = results["arms"][arm], results["paired"][arm]
        y = 85 + i * 41
        label(77, y + 6, NAMES[i], "end")
        x1, x2 = [95 + 750 * run[k] for k in ("search_gain", "fresh_valid_gain")]
        line(x1, y, x2, y, "#8496a9", 3)
        circle(x1, y)
        diamond(x2, y)
        lo, mi, hi = [554 + 182.5 * paired[k] for k in ("low", "delta", "high")]
        line(lo, y, hi, y, BLUE, 3.5)
        for x in (lo, hi):
            line(x, y - 7, x, y + 7, BLUE, 2.3)
        circle(mi, y)
        est, low, high = [signed(paired[k]) for k in ("delta", "low", "high")]
        label(786, y + 6, est, "end", BLUE, 700)
        label(933, y + 6, f"[{low}, {high}]", "end")
    return "\n".join([*lines, "</g></svg>", ""])


if __name__ == "__main__":
    data = json.loads((DOCS / "results/cohort.json").read_text(encoding="utf-8"))
    (DOCS / "figures/transfer.svg").write_text(draw(data), encoding="utf-8")
