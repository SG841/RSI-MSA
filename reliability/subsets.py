"""Reconstruct errors corrected and introduced by changes to multimodal fusion.

Only the text-only and nonverbal ridge probes require the original feature files.
The checked-in membership of each subset is sufficient to verify the counts offline.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

from audit import close, require
from reliability.gate import flips, predictions
from reliability.study import DEFAULT_ROOT
from rsi import diagnostics
from rsi.config import ROOT, load_config, read_json, write_json
from rsi.data import load_splits

MASKS = ROOT / "evidence/validation_subsets.json"


def derive():
    with threadpool_limits(limits=1):
        data = load_splits(load_config()["data"]["path"])
        train, valid = data["train"], data["valid"]
        probes = diagnostics.fit_probes(train, valid)
        masks = diagnostics.make_subsets(valid, probes)
    return {
        "n": len(valid["label"]),
        "indices": {k: np.flatnonzero(v).tolist() for k, v in masks.items()},
    }


def compare(run, membership):
    trials = (0, 6, 7)
    values = [read_json(run / f"nodes/{i:04d}/eval.json") for i in trials]
    y = np.array(values[0]["valid_labels"])
    require(len(y) == membership["n"], "validation size")
    out = {}
    for left, right, before, after in zip(
        trials[:-1], trials[1:], values[:-1], values[1:], strict=True
    ):
        require(before["valid_labels"] == after["valid_labels"], "matching validation labels")
        require(before["seeds"] == after["seeds"], "matching training seeds")
        require(
            read_json(run / f"nodes/{right:04d}/node.json")["parent_id"] == left, "correct parent"
        )
        a, b = predictions(before), predictions(after)
        block = {}
        for key, rows in membership["indices"].items():
            mask = np.isin(np.arange(len(y)), rows) & (y != 0)
            acc = []
            for ev, p in ((before, a), (after, b)):
                acc.append(float(((p[:, mask] > 0) == (y[mask] > 0)).mean()))
                close(ev["diagnostics"]["subsets"][key]["acc2_non0"], acc[-1], "stored subset")
            block[key] = flips(y, a, b, mask) | {
                "parent_accuracy": acc[0],
                "child_accuracy": acc[1],
            }
        for k in ("fixed", "broken", "net"):
            require(
                block["text_misleading"][k] + block["text_reliable"][k] == block["all"][k],
                "text partition",
            )
        out[f"{left}-{right}"] = block
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--out", type=Path, default=Path("analysis/output/reliability/fusion.json"))
    p.add_argument("--with-data", action="store_true")
    p.add_argument("--masks", type=Path, default=MASKS)
    args = p.parse_args()
    recorded = read_json(args.masks)
    if args.with_data:
        require(recorded == derive(), "membership from training-only probes")
    result = compare(args.root / "robust_s4", recorded)
    write_json(args.out, result)
    print("Validated two consecutive fusion edits", args.out)
