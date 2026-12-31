"""Publish a local-only comparison and link every decision to its recorded evidence."""

import argparse
import csv
import json
from pathlib import Path

from final_test import verify_run
from proposals.holdout import jobs
from proposals.pilot import PILOT
from proposals.quality import check_gates
from proposals.study import BASE
from rsi.archive import read_lines
from rsi.config import read_json, write_text


def inspect_run(arm, seed, run):
    cfg, s, ar = verify_run(run)
    folder = run / "strategies"
    policies = read_lines(folder / "strategy_log.jsonl")
    versions = [(folder / f"v{i}.md").read_text() for i in range(s["n_strategy_versions"])]
    data = []
    evaluations = {}
    seen = {}
    for n in ar.nodes:
        i = n["id"]
        d = ar.folder(i)
        ev = read_json(d / "eval.json")
        row = {
            k: n.get(k)
            for k in (
                "id",
                "status",
                "op",
                "parent_id",
                "strategy_version",
                "hypothesis",
                "category",
                "change_summary",
                "score",
                "score_std",
                "delta",
                "se",
                "threshold",
                "error_type",
                "n_repairs",
                "feedback",
                "epochs",
            )
        }
        row["patch"] = (d / "diff.patch").read_text() if i else (d / "recipe.py").read_text()
        if i and (d / "exchanges.json").exists():
            req = read_json(d / "exchanges.json")
            row["response"] = req[0]["response"]
            if arm in ("edit", "v3"):
                row["input"] = req[0]["prompt"]
        if n["n_repairs"]:
            row["repair"] = (d / "failed_0.json").read_text()
        if n["status"] == "invalid":
            row["error"] = ev["error"]
        else:
            evaluations[i] = ev
            row.update(scores=ev["scores"], params=ev["n_params"], mae=ev["valid_mean"]["mae"])
            if i:
                original, loose = check_gates(evaluations[n["parent_id"]], ev, seen, cfg["loop"])
                for key, r in (("strict", original), ("loose", loose)):
                    row[key] = {"threshold": r["threshold"], "blocked": r["feedback"]["blocked"]}
                seen.setdefault(original["prediction_sha256"], i)
            else:
                from reliability.gate import fingerprint

                seen[fingerprint(ev)] = 0
        data.append(row)
    return {
        "arm": arm,
        "search": seed,
        "run": run.name,
        "seeds": cfg["eval"]["seeds"],
        "initial": cfg["strategy_init"],
        "best": s["best_id"],
        "lineage": s["best_lineage"],
        "windows": policies,
        "strategy": versions,
        "rows": data,
    }


def generate(root, out):
    data = {
        key: read_json(out / f"{key}.json")
        for key in ("quality", "primary", "bridge", "probe", "attention")
    }
    data["runs"] = [inspect_run(*job) for job in jobs(root)]
    data["pilot"] = read_json(PILOT / "summary.json")["edits"]
    with (out / "probe.csv").open(encoding="utf-8-sig") as f:
        data["paired"] = list(csv.DictReader(f))
    body = Path(__file__).with_name("browser.html").read_text(encoding="utf-8")
    payload = json.dumps(data, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    safe = payload.replace("&", r"\u0026").replace("<", r"\u003c").replace(">", r"\u003e")
    write_text(out / "explorer.html", body.replace("{{DATA}}", safe))
    print(out / "explorer.html")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=BASE)
    p.add_argument("--out", type=Path, default=Path("analysis/output/proposals"))
    a = p.parse_args()
    generate(a.root, a.out)
