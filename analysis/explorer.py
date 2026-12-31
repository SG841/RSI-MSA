"""Build a self-contained, read-only explorer from audited search runs."""

import argparse
import difflib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analysis.analyze import Results
from audit import audit
from rsi.config import read_json, write_text


def snapshot(path):
    audit(path)
    run = Results(path)
    cfg = run.cfg
    random = cfg["improver"]["type"] == "random"
    rows = []
    for node in run.nodes:
        folder = run.archive.folder(node["id"])
        ev = read_json(folder / "eval.json")
        row = {
            k: node[k]
            for k in (
                "id",
                "parent_id",
                "strategy_version",
                "score",
                "score_std",
                "delta",
                "threshold",
                "se",
                "status",
                "category",
                "hypothesis",
                "change_summary",
                "n_repairs",
                "attempt_errors",
                "epochs",
                "error_type",
            )
        }
        row["patch"] = (folder / "diff.patch").read_text(encoding="utf-8")
        row["repairs"] = []
        for j in range(node["n_repairs"]):
            failure = read_json(folder / f"failed_{j}.json")
            before = (folder / f"failed_{j}.py").read_text()
            after = (
                folder / (f"failed_{j + 1}.py" if j + 1 < node["n_repairs"] else "recipe.py")
            ).read_text()
            row["repairs"].append(
                {
                    "message": failure["error"].strip().splitlines()[-1][:500],
                    "diff": "".join(
                        difflib.unified_diff(
                            before.splitlines(True),
                            after.splitlines(True),
                            fromfile=f"attempt {j + 1}",
                            tofile=f"attempt {j + 2}",
                        )
                    ),
                }
            )
        if not node["id"]:
            row["patch"] = (folder / "recipe.py").read_text(encoding="utf-8")
        if ev["status"] == "ok":
            d = ev["diagnostics"]
            row.update(
                scores=ev["scores"],
                n_params=ev["n_params"],
                mae=ev["valid_mean"]["mae"],
                gap=d["train_valid_gap"]["acc2_gap"],
                subsets={k: [v["n"], v["acc2_non0"]] for k, v in d["subsets"].items()},
                drops={k: v["delta_acc2"] for k, v in d["modality_ablation"].items()},
            )
        else:
            row["error"] = ev["error"][-700:]
        rows.append(row)
    docs = [
        (path / f"strategies/v{i}.md").read_text()
        for i in range(run.summary["n_strategy_versions"])
    ]
    policy = [
        {
            k: m[k]
            for k in (
                "version",
                "first",
                "last",
                "base_version",
                "reverted",
                "incumbent",
                "raw_efficiency",
                "incumbent_score",
                "hard_reverted",
                "invalid_rate",
                "accept_rate",
                "parse_ok",
                "event",
            )
        }
        for m in run.meta
    ]
    return {
        "name": run.name,
        "dataset": run.launch["dataset_kind"],
        "rows": rows,
        "best": run.best,
        "role": "random" if random else cfg["llm"]["provider"],
        "strategy": docs,
        "policy": policy,
        "meta": cfg["meta"]["enabled"],
        "feedback": cfg["improver"]["feedback"],
        "initial": cfg["strategy_init"],
        "seeds": cfg["eval"]["seeds"],
        "searchSeed": cfg["seed"],
        "objective": run.obj,
        "chain": run.lineage,
        "final": {
            i: [ev["score_mean"], ev["test_score_mean"], ev["test_score_std"]]
            for i, ev in run.final.items()
        },
        "testSeeds": run.final[0]["seeds"] if run.final else [],
    }


def generate(paths, out):
    data = json.dumps(
        [snapshot(p) for p in paths], ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    # Never place raw LLM code in markup or a script tag. Rendering uses textContent.
    safe = data.replace("&", r"\u0026").replace("<", r"\u003c").replace(">", r"\u003e")
    page = Path(__file__).with_name("explorer_template.html").read_text(encoding="utf-8")
    write_text(out, page.replace("{{EXPERIMENTS}}", safe))
    print(out)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("runs", nargs="+", type=Path)
    p.add_argument("--out", type=Path, default=Path("analysis/output/explorer.html"))
    args = p.parse_args()
    generate(args.runs, args.out)
