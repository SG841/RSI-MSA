"""Additional matched comparison changing only the initial strategy document."""

from __future__ import annotations

import argparse
import os

from final_test import DEFAULT_SEEDS, final_test, verify_run
from loop import search
from rsi.config import ROOT, load_config
from scripts.study import ARMS, check_completed


def pairs(demo=False):
    if demo:
        return [("demo", "demo_guided")]
    return [(f"full{suffix}", f"guided{suffix}") for suffix in ("", "_s1", "_s2")]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--demo", action="store_true")
    ap.add_argument("--phase", choices=["search", "test"], required=True)
    args = ap.parse_args()
    os.chdir(ROOT)
    runs = ROOT / "runs"
    assignments = pairs(args.demo)
    if args.phase == "test":
        for src, dst in assignments:
            verify_run(runs / src)
            verify_run(runs / dst)
        if not args.demo:
            for name in ARMS:
                for suffix in ("", "_s1", "_s2"):
                    verify_run(runs / (name + suffix))
    for src, dst in assignments:
        cfg = load_config(runs / src / "config.yaml")
        cfg["data"].pop("manifest_sha256")
        cfg.update(exp_name=dst, strategy_init="strategy/lineage_strategy.md")
        path = runs / dst
        if args.phase == "search" and not (path / "summary.json").exists():
            search(cfg, path, resume=path.exists())
        check_completed(path, cfg)
        if args.phase == "test":
            final_test(path, [100, 101] if args.demo else DEFAULT_SEEDS, lineage=True)


if __name__ == "__main__":
    main()
