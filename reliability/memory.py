"""Exploratory arm: derive v0 from six completed validation histories and run new searches."""

from __future__ import annotations

import argparse
import contextlib
import os
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

from audit import audit, require
from reliability.diagnose import trials
from reliability.feedback import code_changes, edit
from reliability.search import search
from reliability.study import DEFAULT_ROOT, SEARCH, check_completed, configuration, roster
from rsi.archive import Archive
from rsi.config import ROOT, load_config, read_json, sha256_file, write_text
from rsi.data import split_dir

STRATEGY = "strategy/validation_memory.md"
ADDED = list(range(1200, 1220))


def memory_roster(root):
    return [("memory", seed, root / f"memory_s{seed}") for seed in SEARCH]


def generate(root):
    """Only root edges in stored search evaluations are read. Never use later retests."""
    moves = []
    for arm, seed, path in roster(root):
        if seed > 2 or arm == "legacy":
            continue
        check_completed(arm, seed, path)
        rows, _ = trials(arm, seed, path)
        candidates = [
            r
            for r in rows
            if r["parent"] == 0 and r["status"] != "invalid" and r["duplicate_of"] is None
        ]
        if not candidates:
            continue
        best = max(candidates, key=lambda r: r["gain"])
        ar = Archive(path)
        changes = code_changes(
            (ar.folder(0) / "recipe.py").read_text(),
            (ar.folder(best["trial"]) / "recipe.py").read_text(),
        )
        diff = edit(best | {"changes": changes})
        row = (
            f"{path.name} #{best['trial']}: {diff} | dS {best['gain']:+.3f}, "
            f"weak net {best['weak_fixes'] - best['weak_breaks']:+d}, "
            f"checks: {best['blocked'] or 'pass'}"
        )
        moves.append((best["paired_pass"], best["gain"], row))
    records = "\n".join(x[2] for x in sorted(moves, key=lambda x: x[:2], reverse=True))
    return (
        f"""## PRIOR VALIDATION EVIDENCE
These independent search histories started at the same baseline. They are evidence, not
inherited changes. Shown: the best non-duplicate root edit in each history, rescored on
12 training seeds. dS is validation gain; weak net is corrections minus new errors.
These are selected results, so gains can be optimistic. No held-out results were used.

{records}

## TRANSFER POLICY
Check the actual parent against these records before editing. Give priority to a simple
single-factor change with positive gain, no weak regression and passing checks. Verify
the hypothesis under the larger seed budget before combining it with any other edit.
If the same change has already been tried here, propose an untried neighboring value
or a distinct single-variable change. Keep a good inherited setting intact unless the
current diagnostics give evidence to reverse it. A configuration-only hypothesis should
modify just one used configuration literal. Copy the rest of the parent exactly. Name
the evidence behind your choice and predict the effect on weak polarity and MAE.

Repeated invalid or identical outputs are not progress. If recent edits do not affect
predictions, check the active forward path and early stopping. Do not spend the window
on repeated changes to inactive code. Treat all historical suggestions as fallible."""
        + "\n"
    )


def config(seed, port):
    cfg = configuration("robust", seed, port)
    cfg["exp_name"] = f"memory_s{seed}"
    cfg["strategy_init"] = STRATEGY
    cfg["eval"]["seeds"].extend(ADDED)
    return cfg


def check_memory(seed, run):
    from urllib.parse import urlsplit

    saved = load_config(run / "config.yaml")
    saved["data"].pop("manifest_sha256")
    require(saved == config(seed, urlsplit(saved["llm"]["base_url"]).port), "memory settings")
    require(
        read_json(run / "launch.json")["strategy_sha256"] == sha256_file(ROOT / STRATEGY),
        "memory document",
    )
    checked = audit(run, include_final=False)
    require(not checked["source_changes"], "memory source")
    return checked


def run_one(seed, run, port):
    if not (run / "summary.json").exists():
        run.parent.mkdir(parents=True, exist_ok=True)
        with (run.parent / f"{run.name}.log").open("a", buffering=1) as out:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                try:
                    search(config(seed, port), run, resume=run.exists())
                except Exception:
                    traceback.print_exc()
                    raise
    return check_memory(seed, run)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=["derive", "verify", "search"])
    p.add_argument("--root", default=DEFAULT_ROOT, type=Path)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--only", type=int, choices=SEARCH, nargs="+")
    p.add_argument("--port", type=int, default=int(os.getenv("PORT", "18081")))
    p.add_argument("--require-no-test-file", action="store_true")
    args = p.parse_args()
    os.chdir(ROOT)
    if args.phase != "search":
        doc = generate(args.root)
        if args.phase == "verify":
            require(doc == (ROOT / STRATEGY).read_text(), "reconstructed memory")
        else:
            if any(path.exists() for _, _, path in memory_roster(args.root)):
                p.error("Use a fresh root for a new exploration")
            write_text(ROOT / STRATEGY, doc)
        print(sha256_file(ROOT / STRATEGY), STRATEGY)
    else:
        if (
            args.require_no_test_file
            and (split_dir(load_config()["data"]["path"]) / "test.npz").exists()
        ):
            p.error("Use a search-only checkout")
        if not os.getenv("RSI_API_KEY"):
            os.environ["RSI_API_KEY"] = (ROOT / ".local/llm-key").read_text().strip()
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            jobs = {
                pool.submit(run_one, s, path, args.port): path
                for _, s, path in memory_roster(args.root)
                if not args.only or s in args.only
            }
            failed = []
            for job in as_completed(jobs):
                path = jobs[job]
                try:
                    report = job.result()
                except Exception as e:
                    print("Interrupted", path, e, flush=True)
                    failed.append(path.name)
                else:
                    summary = read_json(path / "summary.json")
                    print(
                        "Verified",
                        path.name,
                        report["messages"],
                        summary["best_lineage"],
                        flush=True,
                    )
            if failed:
                raise SystemExit(f"Resume interrupted searches: {failed}")
