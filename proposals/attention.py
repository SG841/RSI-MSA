"""Validation-only ablation of initialization order, random pooling and learned attention."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from audit import check_evaluation, close, require
from proposals.library import BASELINE, INITIAL, change, compile_recipe
from proposals.probe import PROBE_SEEDS
from proposals.study import BASE, FINAL, TRAIN
from reliability.gate import flips, predictions
from rsi.config import load_config, read_json, sha256_file, write_json, write_text
from rsi.sandbox import run_evaluator

SEEDS = list(range(3300, 3320))
ROLES = ("root", "init_only", "random_attention", "learned")


def programs():
    learned = compile_recipe(change(INITIAL, "E15"))
    branch = '        if self.txt_pool == "attention":\n            scores = self.attention(text)'
    require(learned.count(branch) == 1, "attention forward marker")
    return {
        "root": BASELINE,
        "init_only": learned.replace(
            branch, branch.replace('if self.txt_pool == "attention":', "if False:")
        ),
        "random_attention": learned.replace(branch, branch + ".detach()"),
        "learned": learned,
    }


def evaluate(job):
    run, role, code = job
    dest = run / "attention_probe" / role
    if not (dest / "eval.json").exists():
        write_text(dest / "recipe.py", code)
        run_evaluator(dest / "recipe.py", run / "config.yaml", dest / "eval.json", seeds=SEEDS)


def study(root, workers=4, verify=True, save=None):
    run = root / "v3_s0"
    cfg = load_config(run / "config.yaml")
    require(not set(SEEDS).intersection(TRAIN + PROBE_SEEDS + FINAL), "ablation overlap")
    codes = programs()
    if not verify:
        require(not (run / "selection.json").exists(), "ablation before selection")
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(evaluate, [(run, k, codes[k]) for k in ROLES]))
    inputs = {}
    data = {}
    for role in ROLES:
        d = run / "attention_probe" / role
        require((d / "recipe.py").read_text() == codes[role], "ablation code")
        ev = read_json(d / "eval.json")
        check_evaluation(ev, cfg["eval"], SEEDS, sha256_file(d / "recipe.py"))
        require(
            ev["source_sha256"] == read_json(run / "launch.json")["dataset_sha256"],
            "ablation split",
        )
        data[role] = ev
        inputs[role] = {
            "sha256": sha256_file(d / "eval.json"),
            "score": ev["score_mean"],
            "mae": ev["valid_mean"]["mae"],
            "epochs": sum(t["epochs_run"] for t in ev["per_seed"]),
        }
    contrasts = {}
    for baseline, candidate in (
        ("root", "init_only"),
        ("init_only", "random_attention"),
        ("random_attention", "learned"),
        ("init_only", "learned"),
        ("root", "learned"),
    ):
        a, b = data[baseline], data[candidate]
        diff = np.subtract(b["scores"], a["scores"])
        y = np.array(a["valid_labels"])
        require(a["valid_labels"] == b["valid_labels"], "matched labels")
        left, right = predictions(a), predictions(b)
        contrasts[candidate + "-" + baseline] = {
            "delta": float(diff.mean()),
            "wins": int((diff > 0).sum()),
            "sd": float(diff.std(ddof=1)),
            "all": flips(y, left, right, y != 0),
            "weak": flips(y, left, right, (y != 0) & (np.abs(y) < 1)),
            "by_seed": diff.tolist(),
        }
    report = {"seeds": SEEDS, "inputs": inputs, "contrasts": contrasts}
    out = run / "attention_probe/report.json"
    if verify:
        close(read_json(out), report, "attention ablation")
    else:
        write_json(out, report)
    if save:
        write_json(save / "attention.json", report)
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=BASE)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    result = study(a.root, a.workers, a.verify, a.out)
    for k, v in result["contrasts"].items():
        print(k, v["delta"], v["wins"], v["weak"]["net"])
