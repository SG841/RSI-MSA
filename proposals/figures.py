"""Print-ready diagrams built from the scored trial archive."""

import argparse
import math
from pathlib import Path

from proposals.results import NAMES, signed
from reliability.figures import BLUE, GRAY, INK, RED, TEAL, Canvas
from rsi.config import read_json, write_text


def workflow():
    c = Canvas("从训练视频先验到提案、判决和策略反思", 268)

    def box(x, y, w, head, lines, ink, fill):
        c.lines.append(
            f'<rect x="{x}" y="{y}" width="{w}" height="89" rx="6" stroke="{ink}" stroke-width="1.6" fill="{fill}"/>'
        )
        c.text(x + w / 2, y + 24, head, ink, bold=True)
        c.text(x + w / 2, y + 51, lines[0])
        c.text(x + w / 2, y + 74, lines[1])

    def right(x, y):
        c.line(x, y, x + 22, y, BLUE, 2.5)
        c.lines.append(f'<path d="M{x + 21} {y - 6}v12l12-6z" fill="{BLUE}"/>')

    box(7, 8, 205, "训练集内四折", ["拟合、早停、测量分开", "输出操作分差和波动"], TEAL, "#eef9f7")
    box(
        245,
        8,
        208,
        "根据反馈选操作",
        ["当前策略与父节点诊断", "只选一项未尝试的配置"],
        BLUE,
        "#f1f6fb",
    )
    box(486, 8, 198, "生成完整代码", ["检查类型和张量维度", "独立进程从头训练"], BLUE, "#f1f6fb")
    box(717, 8, 216, "统一评测与判决", ["十二个种子成对比较", "采纳、拒绝或无效"], BLUE, "#f1f6fb")
    right(212, 53)
    right(453, 53)
    right(684, 53)
    c.lines.append(
        f'<path d="M867 97 V136 H393 V108" stroke="{BLUE}" stroke-width="2.3" fill="none"/>'
    )
    c.lines.append(f'<path d="M386 110 h14l-7-12z" fill="{BLUE}"/>')
    c.text(630, 127, "每轮返回结果，只有采纳的程序可继承", BLUE, bold=True)
    box(
        485,
        170,
        448,
        "每五轮重新评估策略",
        ["汇总得失、重复预测、修复次数与拦截原因", "选择改写基底，必要时回退"],
        TEAL,
        "#eef9f7",
    )
    box(
        7,
        170,
        445,
        "同一冻结模型改写策略",
        ["下一窗口读取新策略，仍需遵守相同操作边界", "无法解析时沿用选中的基底"],
        TEAL,
        "#eef9f7",
    )
    c.line(826, 136, 826, 161, TEAL, 2.3)
    c.lines.append(f'<path d="M819 158h14l-7 12z M464 208v14l-12-7z" fill="{TEAL}"/>')
    c.line(485, 215, 464, 215, TEAL, 2.5)
    c.line(300, 170, 300, 108, TEAL, 2.5)
    c.lines.append(f'<path d="M293 110h14l-7-12z" fill="{TEAL}"/>')
    c.text(161, 137, "策略反馈只改变后续提案", TEAL)
    return c.svg()


def effects(data):
    c = Canvas("相同测试视频上的配对分差与重采样区间", 320)
    refs = ("root", "frozen", "v2", "edit", "gate", "uniform")
    items = [data["contrasts"]["v3-" + k] for k in refs]
    size = max(
        0.20,
        math.ceil(
            5 * max(abs(v) for row in items for k in ("crossed", "video_only") for v in row[k])
        )
        / 5,
    )

    def x(v):
        return 400 + 211 * v / size

    for i in range(-2, 3):
        v = i * size / 2
        c.line(x(v), 40, x(v), 283, INK if i == 0 else GRAY, 1.5 if i == 0 else 1, i == 0)
        c.text(x(v), 306, f"{v:.1f}".replace("-", "−") if i else "0")
    for a, ink, title, open_dot in (
        (199, BLUE, "视频与两类种子", False),
        (425, TEAL, "仅重采样视频", True),
    ):
        c.line(a, 18, a + 35, 18, ink, 2.5)
        c.dot(a + 18, 18, ink, open_dot)
        c.text(a + 46, 24, title, ink, "start", True)
    c.text(780, 24, "分差与三维 95% 区间", BLUE, bold=True)
    for j, (ref, row) in enumerate(zip(refs, items, strict=True)):
        y = 60 + 40 * j
        c.text(158, y + 6, "V3 − " + NAMES[ref], INK, "end", j < 3)
        for field, offset, color in (("crossed", -6, BLUE), ("video_only", 6, TEAL)):
            lo, hi = map(x, row[field])
            c.line(lo, y + offset, hi, y + offset, color, 2.5)
            for loc in (lo, hi):
                c.line(loc, y + offset - 4, loc, y + offset + 4, color, 2)
            c.dot(x(row["delta"]), y + offset, color, field == "video_only")
        c.text(717, y + 6, signed(row["delta"]), BLUE, "end", True)
        c.text(920, y + 6, "[" + ", ".join(map(signed, row["crossed"])) + "]", INK, "end")
    return c.svg()


def quality(data):
    c = Canvas("每组 180 次提案的互斥分解", 238)
    colors = (TEAL, "#92b4d7", "#e2c499", RED)
    names = ("新预测且提分", "新预测未提分", "重复", "无效")
    for j, label in enumerate(names):
        start = (144, 355, 557, 700)[j]
        c.line(start, 16, start + 22, 16, colors[j], 12)
        c.text(start + 32, 22, label, align="start")
    for j, arm in enumerate(("v2", "gate", "edit", "v3", "uniform")):
        row = data[arm]
        values = [
            row["new_positive"],
            row["new_predictions"] - row["new_positive"],
            row["repeated"],
            row["invalid"],
        ]
        if sum(values) != 180:
            raise ValueError("Expected 180 trials per condition")
        y = 52 + j * 37
        c.text(124, y + 6, NAMES[arm], INK, "end", arm == "v3")
        x = 145
        for v, color in zip(values, colors, strict=True):
            w = 4.10 * v
            if w:
                c.line(x, y, x + w, y, color, 23)
                if w >= 27:
                    c.text(
                        x + w / 2,
                        y + 6,
                        str(v),
                        "white" if color in [TEAL, RED] else INK,
                        bold=True,
                    )
            x += w
    return c.svg()


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("analysis/output/proposals"))
    args = ap.parse_args()
    write_text(args.out / "workflow.svg", workflow())
    write_text(args.out / "quality.svg", quality(read_json(args.out / "quality.json")))
    write_text(args.out / "effects.svg", effects(read_json(args.out / "primary.json")))
