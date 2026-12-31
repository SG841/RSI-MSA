"""Portable per-arm archives, independently verifiable with scripts.evidence."""

from __future__ import annotations

import argparse
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from proposals.study import ARMS, BASE, SEEDS
from rsi.config import ROOT, read_json
from scripts.evidence import pack, restore

CONDITIONS = (*ARMS, "frozen")
PACKS = ROOT / "evidence/proposal_archives"


def run_names(arm):
    return [f"{arm}_s{s}" for s in SEEDS]


def package_one(item):
    arm, root, directory = item
    pack([root / k for k in run_names(arm)], directory / f"{arm}.tar.xz")
    return arm


def unpack(directory, root, workers):
    for arm in CONDITIONS:
        doc = read_json(directory / f"{arm}.tar.json")
        if [v["run"] for v in doc["audits"]] != run_names(arm):
            raise ValueError(f"Unexpected group in {arm}")
    if root.exists():
        for arm in CONDITIONS:
            restore(directory / f"{arm}.tar.xz", root, workers)
        return
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        merged = Path(tmp) / "records"
        merged.mkdir()
        for arm in CONDITIONS:
            staging = Path(tmp) / arm
            restore(directory / f"{arm}.tar.xz", staging, workers)
            for name in run_names(arm):
                (staging / name).rename(merged / name)
        merged.rename(root)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=["pack", "restore"])
    p.add_argument("--root", type=Path)
    p.add_argument("--archives", type=Path, default=PACKS)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    if a.action == "pack":
        with ProcessPoolExecutor(max_workers=a.workers) as pool:
            for name in pool.map(
                package_one, [(k, a.root or BASE, a.archives) for k in CONDITIONS]
            ):
                print("Checked and packed", name, flush=True)
    else:
        unpack(a.archives, a.root or ROOT / "runs/_verified_proposals", a.workers)
