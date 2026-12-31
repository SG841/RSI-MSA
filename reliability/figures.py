"""Build print-size vector figures from the archived, unrounded estimates."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from reliability.historical import HISTORY, recheck
from reliability.study import DEFAULT_ROOT
from rsi.config import read_json, write_text

BLUE, TEAL, RED, INK, GRAY = "#24476e", "#056d6b", "#a94723", "#1b2d42", "#ced8e0"


class Canvas:
    def __init__(self, title, h):
        self.lines = [
            f'<svg xmlns="http://www.w3.org/2000/svg" width="940" height="{h}" viewBox="0 0 940 {h}">',
            f"<title>{title}</title>",
            '<g font-family="Liberation Serif, LocalCJK, Noto Serif CJK SC, serif" font-size="17">',
        ]

    def text(self, x, y, s, color=INK, align="middle", bold=False):
        self.lines.append(
            f'<text x="{x:.2f}" y="{y:.2f}" text-anchor="{align}" fill="{color}" '
            f'font-weight="{700 if bold else 400}">{s}</text>'
        )

    def line(self, x, y, end_x, end_y, color=GRAY, width=1, dotted=False):
        dash = ' stroke-dasharray="5 5"' if dotted else ""
        self.lines.append(
            f'<path d="M{x:.2f} {y:.2f}L{end_x:.2f} {end_y:.2f}" '
            f'stroke="{color}" stroke-width="{width}"{dash}/>'
        )

    def dot(self, x, y, color, hollow=False):
        self.lines.append(
            f'<circle cx="{x:.2f}" cy="{y:.2f}" r="5" stroke="{color}" stroke-width="2.5" '
            f'fill="{"white" if hollow else color}"/>'
        )

    def svg(self):
        return "\n".join([*self.lines, "</g></svg>", ""])


def signed(v):
    return f"{v:+.3f}".replace("-", "−")


def history(result):
    c = Canvas("首版第 10 轮相对基线的十二个训练种子验证分差", 244)
    f = result["feedback"]
    c.text(137, 21, "原三个种子", BLUE, bold=True)
    c.text(563, 21, "新增九个复核种子", TEAL, bold=True)
    c.line(250, 2, 250, 211, GRAY, 1.5, True)
    for step in (-1, 0, 1, 2):
        y = 142 - step * 49
        c.line(37, y, 875, y, INK if step == 0 else GRAY, 1.4 if step == 0 else 1)
        c.text(29, y + 5, str(step).replace("-", "−"), align="end")
    for i, (seed, value) in enumerate(
        zip([0, 1, 2, *range(600, 609)], f["paired_deltas"], strict=True)
    ):
        x = 74 + 69 * i
        y = 142 - value * 49
        color = RED if value < 0 else TEAL if i >= 3 else BLUE
        c.line(x, 142, x, y, color, 3)
        c.dot(x, y, color)
        offset = -31 if 0 <= value < 0.23 else (-11 if value > 0 else 22)
        c.text(x, y + offset, signed(value), color)
        c.text(x, 234, seed)
    y = 142 - 49 * result["delta"]
    c.line(37, y, 878, y, BLUE, 1.3, True)
    c.text(932, y - 11, "均值", BLUE, "end")
    c.text(932, y + 9, signed(result["delta"]), BLUE, "end")
    return c.svg()


def intervals(result):
    c = Canvas("测试配对分差与两种重采样区间", 303)
    comparisons = [
        ("legacy-root", "旧版 − 根节点"),
        ("more-root", "仅增种子 − 根节点"),
        ("robust-root", "新版 − 根节点"),
        ("robust-legacy", "新版 − 旧版"),
        ("robust-more", "新版 − 仅增种子"),
    ]
    data = result["contrasts"]
    maximum = max(
        abs(value)
        for k, _ in comparisons
        for field in ("crossed", "video_only")
        for value in data[k][field]
    )
    size = max(math.ceil(maximum * 5) / 5, 0.2)

    def scale(v):
        return 405 + 212 * v / size

    for i in range(-2, 3):
        v = size * i / 2
        x = scale(v)
        c.line(x, 40, x, 269, INK if i == 0 else GRAY, 1.6 if i == 0 else 1, i == 0)
        c.text(x, 292, f"{v:.1f}".replace("-", "−") if i else "0")
    for x, color, title, hollow in [
        (195, BLUE, "视频、搜索与训练种子", False),
        (464, TEAL, "仅视频", True),
    ]:
        c.line(x, 17, x + 36, 17, color, 2.5)
        c.dot(x + 18, 17, color, hollow)
        c.text(x + 46, 23, title, color, "start", True)
    c.text(775, 23, "平均分差与三维 95% 区间", BLUE, bold=True)
    for j, (key, label) in enumerate(comparisons):
        r = data[key]
        base = 63 + 46 * j
        c.text(163, base + 6, label, INK, "end", j in (2, 3))
        for name, offset, color in (("crossed", -6, BLUE), ("video_only", 7, TEAL)):
            lo, hi = map(scale, r[name])
            y = base + offset
            c.line(lo, y, hi, y, color, 2.5)
            for x in (lo, hi):
                c.line(x, y - 4.5, x, y + 4.5, color, 2)
            c.dot(scale(r["delta"]), y, color, name == "video_only")
        c.text(726, base + 6, signed(r["delta"]), BLUE, "end", True)
        c.text(920, base + 6, "[" + ", ".join(map(signed, r["crossed"])) + "]", INK, "end")
    return c.svg()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--out", type=Path, default=Path("analysis/output/reliability"))
    args = p.parse_args()
    write_text(args.out / "history.svg", history(recheck(args.root / HISTORY, True)))
    write_text(args.out / "intervals.svg", intervals(read_json(args.out / "primary.json")))
