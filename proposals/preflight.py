"""Exercise every root edit in a fresh restricted evaluator, without the MOSI files."""

from __future__ import annotations

import argparse
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import yaml

from proposals.library import PILOT_ACTIONS
from proposals.pilot import recipe
from rsi.config import load_config, write_json, write_text
from rsi.data import make_synthetic
from rsi.sandbox import run_evaluator


def check(job):
    folder, op = job
    path = folder / f"{op}.py"
    write_text(path, recipe(op))
    ev = run_evaluator(
        path, folder / "config.yaml", folder / f"{op}.json", seeds=[331], timeout=180
    )
    if ev["status"] != "ok":
        raise ValueError(f"{op}: {ev['error']}")
    if ev["loaded_splits"] != ["train", "valid"] or "seccomp" not in ev["isolation"]:
        raise ValueError("Preflight needs isolated CPU evaluation")
    return {
        "op": op,
        "hash": ev["recipe_sha256"],
        "score": ev["score_mean"],
        "isolation": ev["isolation"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--out", type=Path, default=Path("analysis/output/preflight.json"))
    a = p.parse_args()
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d)
        source = folder / "tiny.pkl"
        make_synthetic(source, seed=925, small=True)
        cfg = load_config()
        cfg["eval"].update(device="cpu", require_isolation=True, max_epochs=1)
        cfg["data"]["path"] = str(source)
        write_text(folder / "config.yaml", yaml.safe_dump(cfg))
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            jobs = [(folder, op) for op in ["root", *PILOT_ACTIONS]]
            rows = list(pool.map(check, jobs))
    write_json(a.out, rows)
    print("Isolated preflight passed for root and", len(rows) - 1, "one-step variants.")
