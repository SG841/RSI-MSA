"""Bundle audited decisions, policy changes and precomputed estimates for offline inspection."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from analysis.explorer import snapshot
from audit import require
from reliability.historical import HISTORY, recheck
from reliability.holdout import complete_roster
from reliability.memory import memory_roster
from reliability.study import DEFAULT_ROOT, FINAL
from rsi.archive import Archive
from rsi.config import read_json, write_text


def run_snapshot(path, arm):
    # Do not use the legacy viewer's pooled mean over the two final seed blocks.
    view = snapshot(path)
    require(view.pop("testSeeds") == FINAL, "unmatched test seeds in viewer")
    view.pop("final")
    view["arm"] = arm
    archive = Archive(path)
    for row, node in zip(view["rows"], archive.nodes, strict=True):
        if "feedback" in node:
            row["guard"] = node["feedback"]
            row["changes"] = node["changes"]
        if node["id"] > 0 and arm == "robust":
            first = read_json(archive.folder(node["id"]) / "exchanges.json")[0]["prompt"]
            row["evidence"] = first.split("## MEASURED PARENT STATE", 1)[1].split("## ANCESTRY", 1)[
                0
            ]
    if path.name == HISTORY:
        view["rows"][10]["recheck"] = recheck(path, verify=True)
    return view


def generate(root, results, out):
    data = {
        "runs": [
            run_snapshot(path, arm) for arm, _, path in complete_roster(root) + memory_roster(root)
        ],
        "primary": read_json(results / "primary.json"),
        "bridge": read_json(results / "bridge.json"),
        "guards": read_json(results / "guards.json"),
        "memory": read_json(results / "memory.json"),
    }
    page = Path(__file__).with_name("browser.html").read_text(encoding="utf-8")
    # Render all free-form prompts, strategy documents and code with textContent.
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    safe = payload.replace("&", r"\u0026").replace("<", r"\u003c").replace(">", r"\u003e")
    write_text(out, page.replace("{{DATA}}", safe))
    print(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--out", type=Path, default=Path("analysis/output/reliability"))
    args = p.parse_args()
    generate(args.root, args.out, args.out / "explorer.html")
