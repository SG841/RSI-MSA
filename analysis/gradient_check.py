"""Offline check of non-updating auxiliary losses on archived validation predictions.

The comparison uses no trained model state or test data. The child process receives
one checked recipe and per-seed validation outputs, and can read only runtime libraries.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from final_test import verify_run
from rsi.config import ROOT, read_json, write_json
from rsi.sandbox import load_recipe, restrict_cpu_worker


def worker():
    import torch

    data = json.load(sys.stdin)
    torch.set_num_threads(1)
    mode = restrict_cpu_worker(required=True)
    recipe = load_recipe(data["code"])
    y = torch.tensor(data["labels"], dtype=torch.float32)
    rows = []
    for values in data["inputs"]:
        z = torch.tensor(values, dtype=torch.float32, requires_grad=True)
        loss = recipe.compute_loss({"pred": z}, y, recipe.CONFIG, 1)
        (grad,) = torch.autograd.grad(loss, z)
        rows.append({"loss": loss.item(), "grad": grad.tolist()})
    print(json.dumps({"isolation": mode, "values": rows}, allow_nan=False))


def gradients(code, labels, inputs):
    env = {
        "PATH": os.environ["PATH"],
        "OMP_NUM_THREADS": "1",
        "OPENBLAS_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONHASHSEED": "0",
    }
    with tempfile.TemporaryDirectory() as tmp:
        p = subprocess.run(
            [sys.executable, "-B", "-m", "analysis.gradient_check", "--worker"],
            cwd=ROOT,
            text=True,
            capture_output=True,
            timeout=60,
            input=json.dumps({"code": code, "labels": labels, "inputs": inputs}),
            env=env | {"HOME": tmp, "TMPDIR": tmp},
        )
    if p.returncode:
        raise RuntimeError(p.stderr[-1200:])
    return json.loads(p.stdout)


def check(run):
    import numpy as np

    _, _, a = verify_run(run)
    base = read_json(a.folder(0) / "eval.json")
    labels = base["valid_labels"]
    values = [r["valid_pred"] for r in base["per_seed"]]

    def compute(i):
        return gradients((a.folder(i) / "recipe.py").read_text(), labels, values)["values"]

    reference = compute(0)
    rows = []
    for n in a.nodes[1:]:
        i = n["id"]
        if n["parent_id"] != 0 or n["status"] == "invalid":
            continue
        ev = read_json(a.folder(i) / "eval.json")
        pred = [r["valid_pred"] for r in ev["per_seed"]]
        same = pred == values
        # One known non-equivalent loss (#6) is the positive control.
        if not same and i != 6:
            continue
        trial = compute(i)
        loss_delta = [b["loss"] - a["loss"] for a, b in zip(reference, trial, strict=True)]
        changes = np.subtract([r["grad"] for r in trial], [r["grad"] for r in reference])
        rows.append(
            {
                "id": i,
                "recipe": n["artifacts"]["recipe.py"],
                "same_validation_predictions": same,
                "loss_delta": loss_delta,
                "changed_gradient_values": int(np.count_nonzero(changes)),
                "max_abs_gradient_delta": float(np.abs(changes).max()),
            }
        )
        print(
            f"#{i} changed {np.count_nonzero(changes)}/{changes.size} gradient coordinates",
            flush=True,
        )
    return {
        "run": run.name,
        "seeds": base["seeds"],
        "logits_per_seed": len(labels),
        "probe_epoch": 1,
        "parent_losses": [r["loss"] for r in reference],
        "trials": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, default=Path("runs/full"))
    parser.add_argument("--out", type=Path, default=Path("analysis/output/gradient_check.json"))
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        worker()
    else:
        write_json(args.out, check(args.run))
