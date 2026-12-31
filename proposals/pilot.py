"""4-fold proposal priors. Read only the official train.npz, never validation or test."""

from __future__ import annotations

import argparse
import hashlib
import json
import lzma
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np

from proposals.library import ACTIONS, BASELINE, INITIAL, PILOT_ACTIONS, change, compile_recipe
from rsi.config import ROOT, load_config, read_json, sha256_file, write_json
from rsi.data import _normalize, feature_dims, manifest, split_dir
from rsi.sandbox import restrict_cpu_worker

PILOT = ROOT / "evidence/proposal_pilot"
CODES = ["root", *PILOT_ACTIONS]
SEEDS = [2500, 2501, 2502]


def folds(groups):
    order = np.random.default_rng(20261230).permutation(np.unique(groups))
    if len(order) != 52:
        raise ValueError("Expected 52 MOSI training videos")
    result = []
    for i in range(4):
        perm = np.roll(order, -13 * i)
        result.append(
            {
                "fit": perm[19:].tolist(),
                "stop": perm[13:19].tolist(),
                "assess": perm[:13].tolist(),
            }
        )
    return result


def source():
    path = load_config()["data"]["path"]
    train = split_dir(path) / "train.npz"
    digest = sha256_file(train)
    if digest != manifest(path)["splits"]["train"]["sha256"]:
        raise ValueError("Training split mismatch")
    with np.load(train, allow_pickle=False) as f:
        data = {k: f[k] for k in ("label", "group", "mask", "text", "audio", "vision")}
    return data, digest


def init():
    global arrays, ev, plan, isolation
    import torch
    import torch._dynamo  # noqa: F401

    from rsi import evaluator  # noqa: F401

    torch.set_num_threads(1)
    arrays, _ = source()
    ev = load_config()["eval"] | {"require_isolation": True, "device": "cpu"}
    plan = folds(arrays["group"])
    temp = getattr(sys.modules.get("torch.distributed.nn.jit.instantiator"), "_TEMP_DIR", None)
    if temp is not None:
        temp.cleanup()
    isolation = restrict_cpu_worker(required=True)


@lru_cache(maxsize=1)
def inner_split(i):
    import torch

    from rsi.evaluator import as_tensors

    # train_one uses the key "test" for a post-checkpoint prediction. Here it
    # points exclusively to the 13 assessment videos WITHIN the training file.
    parts = {}
    for name, role in (("train", "fit"), ("valid", "stop"), ("test", "assess")):
        take = np.isin(arrays["group"], plan[i][role])
        parts[name] = {key: value[take] for key, value in arrays.items()}
    parts = _normalize(parts)
    tensors = {key: as_tensors(v, torch.device("cpu")) for key, v in parts.items()}
    return parts, tensors


def recipe(op):
    return BASELINE if op == "root" else compile_recipe(change(INITIAL, op))


def run_cell(op, i):
    import torch

    from rsi.evaluator import train_one

    data, tensors = inner_split(i)
    code = recipe(op)
    rows = []
    for seed in SEEDS:
        r, _, params, _ = train_one(
            code, feature_dims(data), data, tensors, ev, seed, torch.device("cpu")
        )
        if r["stop_reason"] == "timeout":
            raise RuntimeError("Incomplete pilot")
        rows.append(
            {
                "seed": seed,
                "best_epoch": r["best_epoch"],
                "epochs": r["epochs_run"],
                "parameters": params,
                "valid_scores": [s["score"] for s in r["trace"]],
                "held_score": r["test_score"],
                "held_pred": r["test_pred"],
            }
        )
    return {
        "id": op,
        "fold": i,
        "rows": rows,
        "isolation": isolation,
        "recipe": hashlib.sha256(code.encode()).hexdigest(),
    }


def run(work, workers):
    data, digest = source()
    work.mkdir(parents=True, exist_ok=True)
    index = {
        "source": "train.npz",
        "sha256": digest,
        "groups": data["group"].tolist(),
        "labels": data["label"].tolist(),
        "folds": folds(data["group"]),
        "seeds": SEEDS,
    }
    if (work / "index.json").exists() and read_json(work / "index.json") != index:
        raise ValueError("Different data in pilot directory")
    write_json(work / "index.json", index)
    with ProcessPoolExecutor(max_workers=workers, initializer=init) as pool:
        jobs = {}
        for i in range(4):
            for op in CODES:
                path = work / f"{i}-{op}.json"
                if not path.exists():
                    jobs[pool.submit(run_cell, op, i)] = path
        for j, f in enumerate(as_completed(jobs), 1):
            result = f.result()
            write_json(jobs[f], result)
            if j % 8 == 0 or j == len(jobs):
                print(f"Completed {j}/{len(jobs)} pilot cells", flush=True)


def verify(work, rebuild=False):
    from audit import close, require
    from rsi.metrics import msa_metrics, objective

    idx = read_json(work / "index.json")
    compressed = work / "cells.json.xz"
    cells = None
    if not rebuild and compressed.exists():
        with lzma.open(compressed, "rt", encoding="utf-8") as src:
            cells = json.load(src)
        require(len(cells) == 4 * len(CODES), "pilot coverage")
    groups = np.asarray(idx["groups"])
    y = np.array(idx["labels"])
    require(
        idx["source"] == "train.npz" and idx["seeds"] == SEEDS and len(y) == len(groups) == 1284,
        "pilot source",
    )
    require(idx["folds"] == folds(groups), "pilot video assignment")
    scores = {op: [] for op in CODES}
    total_epochs = 0
    for i, part in enumerate(idx["folds"]):
        target = y[np.isin(groups, part["assess"])]
        for op in CODES:
            cell = cells[f"{i}-{op}"] if cells is not None else read_json(work / f"{i}-{op}.json")
            require(
                cell["id"] == op and cell["fold"] == i and "seccomp" in cell["isolation"],
                "pilot cell",
            )
            require(
                cell["recipe"] == hashlib.sha256(recipe(op).encode()).hexdigest(), "pilot recipe"
            )
            require([r["seed"] for r in cell["rows"]] == SEEDS, "pilot seeds")
            current = []
            for row in cell["rows"]:
                require(
                    row["best_epoch"] == int(np.argmax(row["valid_scores"])) + 1
                    and row["epochs"] == len(row["valid_scores"]) <= 30,
                    "pilot early stopping",
                )
                total_epochs += row["epochs"]
                score = objective(msa_metrics(row["held_pred"], target))
                close(score, row["held_score"], "fold assessment score")
                current.append(score)
            scores[op].append(current)
    records = {}
    for op in PILOT_ACTIONS:
        diff = np.subtract(scores[op], scores["root"])
        fold = diff.mean(1)
        records[op] = {
            "field": ACTIONS[op][0],
            "value": ACTIONS[op][1],
            "mean": float(diff.mean()),
            "sd": float(fold.std(ddof=1)),
            "wins": int((fold > 0).sum()),
            "folds": fold.tolist(),
        }
    summary = {
        "seed_fits": len(CODES) * len(SEEDS) * 4,
        "epochs": total_epochs,
        "reference": scores["root"],
        "edits": records,
    }
    if rebuild:
        write_json(work / "summary.json", summary)
    else:
        close(summary, read_json(work / "summary.json"), "training-only pilot")
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--verify", action="store_true")
    p.add_argument(
        "--compact",
        action="store_true",
        help="Write the portable cells.json.xz alongside new pilot results",
    )
    a = p.parse_args()
    if a.out is None:
        a.out = PILOT if a.verify else ROOT / "runs/proposal-pilot"
    if not a.verify and (a.out / "cells.json.xz").exists():
        p.error("Run new pilots in a fresh directory")
    if not a.verify:
        run(a.out, a.workers)
    stats = verify(a.out, not a.verify)
    if a.compact and not a.verify:
        records = {file.stem: read_json(file) for file in sorted(a.out.glob("[0-3]-*.json"))}
        with lzma.open(a.out / "cells.json.xz", "wt", encoding="utf8") as dest:
            json.dump(records, dest, separators=(",", ":"))
        verify(a.out)
    print("Verified", stats["seed_fits"], "fits,", stats["epochs"], "epochs")
