"""Sequential, matched-budget study. All searches finish before any holdout evaluation."""

from __future__ import annotations

import argparse
import copy
import os
import subprocess
import sys
from pathlib import Path

from audit import audit
from final_test import DEFAULT_SEEDS, final_test, verify_run
from loop import search
from rsi.config import DEFAULT, ROOT, load_config, read_json, validate, validate_seeds
from scripts.policy_probe import probe

ARMS = ("full", "score_only", "no_meta", "random")
CPU_MODEL = "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF@b17cb02dd882d5b6ab62fc777ad2995f19668350/Q8_0/llama.cpp-b8121"


def plan(base, seeds, prefix=""):
    validate_seeds(seeds)
    for seed in seeds:
        for arm in ARMS:
            cfg = copy.deepcopy(base)
            cfg["seed"] = seed
            cfg["exp_name"] = prefix + arm + (f"_s{seed}" if seed else "")
            cfg["improver"].update(
                type="random" if arm == "random" else "llm",
                feedback="score_only" if arm == "score_only" else "full",
            )
            cfg["meta"]["enabled"] = arm in {"full", "score_only"}
            validate(cfg)
            yield arm, cfg, ROOT / "runs" / cfg["exp_name"]


def check_completed(run, expected):
    cfg, _, _ = verify_run(run)
    cfg["data"].pop("manifest_sha256", None)
    clean = copy.deepcopy(expected)
    clean["llm"]["api_key"] = "EMPTY"
    if cfg["improver"]["type"] == clean["improver"]["type"] == "random":
        # A random draw never constructs ChatClient. Its dormant service URL
        # and model revision do not define the experimental treatment.
        if read_json(run / "summary.json")["llm_usage"]["calls"] != 0:
            raise ValueError("The random control unexpectedly used a model")
        cfg.pop("llm")
        clean.pop("llm")
    if cfg != clean:
        raise ValueError(f"{run} configuration differs. Specify a distinct --prefix.")
    checked = audit(run, include_final=False)
    if checked["source_changes"]:
        raise ValueError(f"Code changed after search: {checked['source_changes']}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default=DEFAULT)
    ap.add_argument("--phase", choices=["all", "search", "probe", "test", "analyze"], default="all")
    ap.add_argument("--search-seeds", nargs="+", type=int, default=[0])
    ap.add_argument("--test-seeds", nargs="+", type=int, default=DEFAULT_SEEDS)
    ap.add_argument("--prefix", default="")
    ap.add_argument("--out", type=Path, default=ROOT / "analysis/output")
    ap.add_argument("--probes", action="store_true", help="Include paired branches before testing")
    ap.add_argument(
        "--cpu-profile", action="store_true", help="Use scripts/serve_cpu.sh with Linux isolation"
    )
    ap.add_argument("--only", choices=ARMS, help="Schedule one arm during search only")
    ap.add_argument("--set", nargs="*")
    args = ap.parse_args()
    os.chdir(ROOT)
    validate_seeds(args.test_seeds)
    base = load_config(args.config, args.set)
    if args.cpu_profile:
        base["llm"].update(
            base_url=f"http://127.0.0.1:{os.environ.get('PORT', '18081')}/v1",
            model_revision=CPU_MODEL,
            provider="openai",
        )
        base["eval"].update(device="cpu", require_isolation=True)
    if set(args.test_seeds) & set(base["eval"]["seeds"]):
        ap.error("Search and final seeds must be disjoint")
    jobs = list(plan(base, args.search_seeds, args.prefix))
    if args.only:
        if args.phase != "search":
            ap.error("--only is restricted to --phase search")
        jobs = [j for j in jobs if j[0] == args.only]
    if args.phase in {"all", "search"}:
        for _, cfg, run in jobs:
            if (run / "summary.json").exists():
                check_completed(run, cfg)
                print(f"Verified existing {run.name}", flush=True)
                continue
            print(f"Starting {run.name}", flush=True)
            search(cfg, run, resume=run.exists())
        if args.phase == "search":
            return
    # No holdout is opened until the complete roster has been checked.
    for _, cfg, run in jobs:
        check_completed(run, cfg)
    if args.phase == "probe" or (args.phase == "all" and args.probes):
        for arm, _, run in jobs:
            if arm == "full":
                path = run.parent / "_policy" / run.name
                probe(run, path)
                probe(run, path, verify=True)
    if args.phase in {"test", "all"}:
        for _, _, run in jobs:
            final_test(run, args.test_seeds, lineage=True)
            audit(run)
    if args.phase in {"analyze", "all"}:
        for i, seed in enumerate(args.search_seeds):
            block = jobs[i * 4 : i * 4 + 4]
            dst = args.out if len(jobs) == 4 else args.out / f"seed{seed}"
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "analysis.analyze",
                    *(str(p) for _, _, p in block),
                    "--out",
                    str(dst),
                ],
                check=True,
            )

        paths = [str(job[2]) for job in jobs]
        if base["eval"]["objective"] == "acc2_f1" and all(
            (p / "final_test.json").exists() for _, _, p in jobs
        ):
            subprocess.run(
                [sys.executable, "-m", "analysis.cohort", *paths, "--out", str(args.out)],
                check=True,
            )
        subprocess.run(
            [
                sys.executable,
                "-m",
                "analysis.explorer",
                *paths,
                "--out",
                str(args.out / "explorer.html"),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
