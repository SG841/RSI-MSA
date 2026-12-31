"""Post-hoc 2×2 intervention on the archived full #6 loss. Never updates the search."""

from __future__ import annotations

import argparse
from pathlib import Path
from statistics import mean, stdev

import numpy as np

from audit import check_evaluation, require
from rsi.archive import Archive
from rsi.config import load_config, read_json, sha256_file, write_json, write_text
from rsi.sandbox import protected_hashes, run_evaluator, static_check

SOURCE = "bcc21ab04b4e1ebccaa915220fe16fe88efc3d32762c7a40245db377f3be4730"


def cases(run):
    a = Archive(run)
    for i in (0, 6):
        a.verify_node(i)
    node = a.nodes[6]
    require(
        node["parent_id"] == 0 and node["artifacts"]["recipe.py"] == SOURCE,
        "wrong archived loss case",
    )
    root = (a.folder(0) / "recipe.py").read_text()
    child = (a.folder(6) / "recipe.py").read_text()
    yield "root", root
    for encoding in ("sign", "binary"):
        for weight in ("high", "low"):
            code = child
            if encoding == "binary":
                code = code.replace(
                    "sign_target = torch.sign(label)", "sign_target = (label > 0).float()"
                )
            if weight == "low":
                code = code.replace(
                    "return bce_loss + 0.5 * l1_loss", "return 0.05 * bce_loss + 0.5 * l1_loss"
                )
            yield f"{encoding}_{weight}", code


def summarize(ev):
    label = np.asarray(ev["valid_labels"])
    for r in ev["per_seed"]:
        pred = np.array(r["valid_pred"])
        yield {
            "seed": r["seed"],
            "score": r["score"],
            "mae": r["valid"]["mae"],
            "mean_pred": float(pred.mean()),
            "positive_rate": float((pred[label != 0] > 0).mean()),
            "positive_recall": float((pred[label > 0] > 0).mean()),
            "negative_recall": float((pred[label < 0] <= 0).mean()),
            "epochs": r["epochs_run"],
        }


def examine(run, out, verify=False):
    cfg = load_config(run / "config.yaml")
    evaluated = {}
    files = {}
    lock = read_json(run / "protected_hashes.json")
    require(lock == protected_hashes(), "protected files")
    for name, code in cases(run):
        folder = out / name
        recipe = folder / "recipe.py"
        require(static_check(code)[0], "unsafe diagnostic recipe")
        if not verify and not recipe.exists():
            write_text(recipe, code)
        require(recipe.read_text() == code, "diagnostic recipe changed")
        digest = sha256_file(recipe)
        files[str(recipe.relative_to(out))] = digest
        rows = []
        for start in range(300, 312, 3):
            dst = folder / f"{start}.json"
            seeds = list(range(start, start + 3))
            if verify or dst.is_file():
                ev = read_json(dst)
            else:
                require(lock == protected_hashes(), "evaluation drift")
                ev = run_evaluator(
                    recipe, run / "config.yaml", dst, seeds=seeds, timeout=cfg["eval"]["timeout"]
                )
            check_evaluation(ev, cfg["eval"], seeds, digest)
            files[str(dst.relative_to(out))] = sha256_file(dst)
            rows.extend(summarize(ev))
        stats = {k: mean(r[k] for r in rows) for k in rows[0] if k != "seed"}
        evaluated[name] = {"stats": stats, "rows": rows}
        print(
            name,
            round(stats["score"], 3),
            round(stats["mae"], 3),
            round(stats["positive_recall"], 3),
            flush=True,
        )
    deltas = {}
    for weight in ("high", "low"):
        diffs = [
            b["score"] - a["score"]
            for a, b in zip(
                evaluated[f"sign_{weight}"]["rows"],
                evaluated[f"binary_{weight}"]["rows"],
                strict=True,
            )
        ]
        deltas[weight] = {
            "score_delta": mean(diffs),
            "sample_sd": stdev(diffs),
            "positive": sum(d > 0 for d in diffs),
        }
    result = {"source_sha256": SOURCE, "arms": evaluated, "recoding": deltas, "artifacts": files}
    if verify:
        require(read_json(out / "results.json") == result, "loss-case results")
    else:
        write_json(out / "results.json", result)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path, help="The original full run, search seed 0")
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    examine(a.run, a.run.parent / "_loss_probe" / a.run.name, a.verify)
