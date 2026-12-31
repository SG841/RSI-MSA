"""Run the search. This process never imports a proposed model or opens holdout data."""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.metadata
import json
import os
import platform
import random
import subprocess
import time
from collections import Counter
from pathlib import Path

import yaml

from rsi.archive import Archive, decision, read_lines
from rsi.config import DEFAULT, ROOT, load_config, read_json, sha256_file, write_json, write_text
from rsi.data import manifest
from rsi.improver import LLMImprover, RandomImprover
from rsi.llm_client import ChatClient, exchange_markdown
from rsi.meta import StrategyManager
from rsi.recipe_utils import diff_recipe
from rsi.sandbox import protected_hashes, run_evaluator, static_check


def provenance():
    def git(*args):
        try:
            return subprocess.check_output(
                ["git", *args], cwd=ROOT, text=True, stderr=subprocess.DEVNULL
            ).strip()
        except (OSError, subprocess.CalledProcessError):
            return None

    files = [ROOT / "loop.py", *sorted((ROOT / "rsi").glob("*.py"))]
    return {
        "git_commit": git("rev-parse", "HEAD"),
        "dirty": bool(git("status", "--porcelain", "--untracked-files=no")),
        "source": {str(p.relative_to(ROOT)): sha256_file(p) for p in files},
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": {
            k: importlib.metadata.version(k)
            for k in ("torch", "numpy", "scikit-learn", "scipy", "openai", "pyyaml")
        },
    }


def init_run(cfg, run, overwrite, resume):
    if run.is_symlink():
        raise ValueError("Run directory cannot be a symlink")
    if run.exists() and overwrite:
        backup = run.parent / "_backups" / f"{run.name}-{time.time_ns()}"
        backup.parent.mkdir(parents=True, exist_ok=True)
        run.rename(backup)
        print("Previous run preserved at", backup)
    if not resume:
        run.mkdir(parents=True, exist_ok=False)
    elif not (run / "launch.json").is_file():
        raise ValueError("No interrupted launch to resume")
    snapshot = copy.deepcopy(cfg)
    snapshot["llm"]["api_key"] = "EMPTY"
    info = manifest(cfg["data"]["path"])
    snapshot["data"]["manifest_sha256"] = hashlib.sha256(
        json.dumps(info, sort_keys=True).encode()
    ).hexdigest()
    cfg_path = run / "config.yaml"
    initial = Path(cfg["strategy_init"]).read_text(encoding="utf-8").strip() + "\n"
    baseline = Path(cfg["baseline_recipe"]).read_text(encoding="utf-8").rstrip() + "\n"
    locks = protected_hashes()
    if resume:
        launch = read_json(run / "launch.json")
        if (
            load_config(cfg_path) != snapshot
            or read_json(run / "protected_hashes.json") != locks
            or launch["source"] != provenance()["source"]
            or any(
                hashlib.sha256(text.encode()).hexdigest() != launch[key]
                for key, text in (("strategy_sha256", initial), ("baseline_sha256", baseline))
            )
        ):
            raise ValueError("Settings, data, or executable changed since the original run")
        if (run / "summary.json").exists() and read_json(run / "summary.json")[
            "status"
        ] == "complete":
            raise ValueError("Run is already complete")
        if (run / "violation.json").exists() or (run / "selection.json").exists():
            raise ValueError("Cannot resume an invalid or already tested run")
    else:
        write_text(cfg_path, yaml.safe_dump(snapshot, sort_keys=False, allow_unicode=True))
        write_json(run / "protected_hashes.json", locks)
        launch = provenance() | {
            "start": time.time(),
            "config_sha256": sha256_file(cfg_path),
            "baseline_sha256": hashlib.sha256(baseline.encode()).hexdigest(),
            "strategy_sha256": hashlib.sha256(initial.encode()).hexdigest(),
            "dataset_kind": info["kind"],
            "dataset_sha256": info["source_sha256"],
        }
        write_json(run / "launch.json", launch)
    return initial, baseline, locks, launch


def restore(archive, strategy, rng, improver, client, cfg):
    """Replay the random streams up to the last durable archive append, with no API calls."""

    def account(x):
        if client.client is None:
            client.chat(x["system"], x["prompt"])
            if x["response"] != client.last["response"]:
                raise ValueError("Mock replay diverged")
            client.usage["seconds"] += x["seconds"] - client.last["seconds"]
        else:
            client.counter[x["kind"]] += 1
            client.usage["calls"] += 1
            for key in ("prompt_tokens", "completion_tokens", "seconds"):
                client.usage[key] += x[key]

    records = read_lines(strategy.folder / "strategy_log.jsonl")
    strategy.restore(records)
    if strategy.docs[0] != (strategy.folder / "v0.md").read_text(encoding="utf-8"):
        raise ValueError("Original strategy changed")
    for r in records:
        if r["event"] == "update":
            account(read_json(strategy.folder / f"v{r['next_version']}_meta_exchange.json"))
    for i in range(len(archive.nodes)):
        archive.verify_node(i)
        if i == 0:
            continue
        if client is not None:
            rng.random()  # one random.choices draw per proposed child
            for x in read_json(archive.folder(i) / "exchanges.json"):
                account(x)
        else:
            improver.propose(archive.nodes[0], (archive.folder(0) / "recipe.py").read_text())
    # Preserve any unfinished trial separately. It cannot become a parent.
    partial = archive.folder(len(archive.nodes))
    if partial.exists():
        partial.rename(archive.run / f"interrupted-{partial.name}-{time.time_ns()}")


def evaluate(run, folder, evcfg):
    return run_evaluator(
        folder / "recipe.py",
        run / "config.yaml",
        folder / "eval.json",
        timeout=evcfg["timeout"],
        seeds=evcfg["seeds"],
    )


def baseline_node(cfg, archive, code):
    folder = archive.folder(0)
    write_text(folder / "recipe.py", code)
    write_text(folder / "diff.patch", "")
    ev = evaluate(archive.run, folder, cfg["eval"])
    if ev["status"] != "ok":
        raise RuntimeError(f"Baseline evaluation failed: {ev['error']}")
    archive.add(
        {
            "id": 0,
            "parent_id": None,
            "parent_score": None,
            "status": "accepted",
            "score": ev["score_mean"],
            "score_std": ev["score_std"],
            "delta": None,
            "se": None,
            "threshold": None,
            "category": "baseline",
            "hypothesis": "Initial late fusion",
            "change_summary": "Initial late fusion",
            "strategy_version": 0,
            "n_repairs": 0,
            "static_violations": [],
            "attempt_errors": [],
            "error_type": None,
            "acc2_gap": ev["diagnostics"]["train_valid_gap"]["acc2_gap"],
            "epochs": sum(ev["diagnostics"]["epochs_run"]),
            "eval_time": ev["eval_time"],
        }
    )
    print(f"#0 baseline = {ev['score_mean']:.4f} ± {ev['score_std']:.4f}", flush=True)


def try_proposal(cfg, improver, archive, i, parent, parent_code, proposal, strategy):
    folder = archive.folder(i)
    errors, violations = [], []
    elapsed = 0.0
    repairs = 0
    while True:
        if proposal.exchanges:
            ex = proposal.exchanges[-1]
            write_text(folder / f"llm_{repairs}_{ex['kind']}.md", exchange_markdown(ex))
            write_json(folder / "exchanges.json", proposal.exchanges)
        code = proposal.code
        write_text(folder / "recipe.py", code)
        write_text(folder / "diff.patch", diff_recipe(parent_code, code, parent["id"], i))
        if proposal.parse_error or not code:
            ev = {
                "status": "error",
                "error_type": "ParseError",
                "error": proposal.parse_error or "No code",
            }
        else:
            ok, reason = static_check(code)
            if not ok:
                violations.append(reason)
                ev = {"status": "error", "error_type": "StaticViolation", "error": reason}
            else:
                ev = evaluate(archive.run, folder, cfg["eval"])
                elapsed += ev.get("eval_time", 0.0)
        if ev["status"] == "ok":
            break
        write_json(folder / "eval.json", ev)
        errors.append(ev["error_type"])
        if repairs >= cfg["loop"]["max_repairs"] or isinstance(improver, RandomImprover):
            break
        write_text(folder / f"failed_{repairs}.py", code)
        write_json(folder / f"failed_{repairs}.json", ev)
        repair = improver.repair(proposal, f"{ev['error_type']}: {ev['error']}")
        if repair is None:
            break
        proposal = repair
        repairs += 1
    d = decision(parent, ev, cfg["loop"])
    metadata = proposal.metadata or {
        "category": "other",
        "hypothesis": "",
        "change_summary": proposal.parse_error,
    }
    diag = ev.get("diagnostics", {})
    node = {
        "id": i,
        "parent_id": parent["id"],
        "parent_score": parent["score"],
        **metadata,
        **d,
        "strategy_version": strategy.version,
        "n_repairs": repairs,
        "attempt_errors": errors,
        "error_type": ev.get("error_type"),
        "static_violations": violations,
        "acc2_gap": diag.get("train_valid_gap", {}).get("acc2_gap"),
        "epochs": sum(diag.get("epochs_run", [])),
        "eval_time": elapsed,
    }
    return node


def summary(archive, launch, strategy, client, intact):
    best = archive.best()
    attempts = archive.nodes[1:]
    counts = Counter(n["status"] for n in attempts)
    run = archive.run
    targets = ["launch.json", "archive.jsonl", "config.yaml", "protected_hashes.json"]
    targets.extend(
        str(p.relative_to(run)) for p in sorted(strategy.folder.iterdir()) if p.is_file()
    )
    return {
        "status": "complete" if intact else "violation",
        "protected_files_intact": intact,
        "sealed": {key: sha256_file(run / key) for key in targets},
        "baseline_score": archive.nodes[0]["score"],
        "best_score": best["score"],
        "best_id": best["id"],
        "best_lineage": [n["id"] for n in archive.lineage(best["id"])],
        "n_accepted": counts["accepted"],
        "n_rejected": counts["rejected"],
        "n_invalid": counts["invalid"],
        "n_repairs": sum(n["n_repairs"] for n in attempts),
        "n_static_violations": sum(len(n["static_violations"]) for n in attempts),
        "n_strategy_versions": len(strategy.docs),
        "llm_usage": client.usage if client else {"calls": 0},
        "wall_time_sec": time.time() - launch["start"],
        "eval_time_sec": sum(n["eval_time"] for n in archive.nodes),
        "completed_epochs": sum(n["epochs"] for n in archive.nodes),
    }


def search(cfg, run, *, overwrite=False, resume=False, client_factory=ChatClient):
    if cfg["improver"]["type"] == "random":
        cfg["meta"]["enabled"] = False
    initial, code, locks, launch = init_run(cfg, run, overwrite, resume)
    rng = random.Random(cfg["seed"])
    archive = Archive(run)
    client = None
    mode = cfg["improver"]["feedback"]
    if cfg["improver"]["type"] == "llm":
        client = client_factory(cfg["llm"], cfg["search_space"], cfg["seed"])
        improver = LLMImprover(client, mode, cfg["eval"]["max_params"])
    else:
        improver = RandomImprover(cfg["search_space"], cfg["seed"])
    strategy = StrategyManager(cfg["meta"], client, initial, run / "strategies", mode)
    if resume:
        restore(archive, strategy, rng, improver, client, cfg)

    def check(i):
        try:
            if (
                protected_hashes() != locks
                or read_json(run / "protected_hashes.json") != locks
                or sha256_file(run / "config.yaml") != launch["config_sha256"]
                or read_json(run / "launch.json") != launch
            ):
                raise ValueError("Protected inputs changed")
        except (ValueError, OSError) as exc:
            write_json(run / "violation.json", {"iteration": i, "error": str(exc)})
            write_json(
                run / "summary.json", {"status": "violation", "protected_files_intact": False}
            )
            raise RuntimeError(f"Integrity violation at iteration {i}") from exc

    check(0)
    if not archive.nodes:
        baseline_node(cfg, archive, code)
    for i in range(len(archive.nodes), cfg["loop"]["iterations"] + 1):
        check(i)
        strategy.maybe_update(i, archive.nodes[1:])
        parent = (
            archive.select_parent(rng, cfg["loop"]["parent_tau"]) if client else archive.nodes[0]
        )
        pid = parent["id"]
        archive.verify_node(pid)
        folder = archive.folder(pid)
        parent_code = (folder / "recipe.py").read_text(encoding="utf-8")
        n_history = cfg["loop"]["history_len"]
        history = archive.nodes[1:][-n_history:] if n_history else []
        proposal = improver.propose(
            parent,
            parent_code,
            read_json(folder / "eval.json"),
            history,
            archive.lineage(pid),
            strategy.text,
        )
        check(i)
        node = try_proposal(cfg, improver, archive, i, parent, parent_code, proposal, strategy)
        check(i)
        archive.add(node)
        score = f"{node['score']:.4f}" if node["score"] is not None else node["error_type"]
        print(
            f"#{i} <- #{pid} v{strategy.version} {node['status']} {score} "
            f"repairs={node['n_repairs']} best=#{archive.best()['id']}",
            flush=True,
        )
    strategy.finalize(archive.nodes[1:])
    check(len(archive.nodes))
    for i in range(len(archive.nodes)):
        archive.verify_node(i)
    result = summary(archive, launch, strategy, client, True)
    write_json(run / "summary.json", result)
    print(f"Sealed {run} • best lineage {result['best_lineage']}", flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT)
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--overwrite", action="store_true", help="Move old run to runs/_backups first"
    )
    group.add_argument(
        "--resume", action="store_true", help="Continue the same configuration after interruption"
    )
    parser.add_argument("--set", nargs="*")
    args = parser.parse_args()
    os.chdir(ROOT)
    cfg = load_config(args.config, args.set)
    search(cfg, ROOT / "runs" / cfg["exp_name"], overwrite=args.overwrite, resume=args.resume)


if __name__ == "__main__":
    main()
