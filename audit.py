"""Reconstruct a sealed search from raw messages, predictions and immutable records.

No model service, test features or saved weights are needed. Optional retraining reads
train and valid only, in fresh isolated interpreters.
"""

from __future__ import annotations

import argparse
import math
import os
import random
import tempfile
from collections import Counter
from pathlib import Path

for _key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[_key] = "1"

import numpy as np
from threadpoolctl import threadpool_limits

from final_test import verify_run
from rsi import diagnostics
from rsi.archive import read_lines
from rsi.config import ROOT, read_json, sha256_file, validate_seeds, write_json
from rsi.data import load_splits
from rsi.improver import RandomImprover
from rsi.llm_client import clean_response, exchange_markdown
from rsi.meta import assess, window_stats
from rsi.metrics import aggregate, msa_metrics, objective
from rsi.prompts import (
    SYSTEM_META,
    SYSTEM_PROPOSE,
    build_meta_prompt,
    build_proposal_prompt,
    build_repair_prompt,
    parse_response,
    parse_strategy,
)
from rsi.recipe_utils import diff_recipe
from rsi.sandbox import run_evaluator, static_check


def require(condition, what):
    if not condition:
        raise ValueError(f"Audit failed: {what}")


def close(a, b, what, atol=1e-9):
    if isinstance(a, dict):
        require(a.keys() == b.keys(), what + " keys")
        for k in a:
            close(a[k], b[k], f"{what}.{k}", atol)
    elif isinstance(a, list):
        require(len(a) == len(b), what + " length")
        for k, (left, right) in enumerate(zip(a, b, strict=True)):
            close(left, right, f"{what}[{k}]", atol)
    elif isinstance(a, (float, int)) and isinstance(b, (float, int)):
        require(math.isclose(a, b, abs_tol=atol, rel_tol=0), f"{what}: expected {a}, recorded {b}")
    else:
        require(a == b, what)


def check_evaluation(ev, cfg, seeds, recipe_hash, data=None, final=False):
    require(ev["status"] == "ok" and ev["seeds"] == seeds, "evaluation seeds")
    require(ev["recipe_sha256"] == recipe_hash, "evaluated source")
    require(ev["objective"] == cfg["objective"], "objective")
    require(
        ev["loaded_splits"] == (["train", "valid", "test"] if final else ["train", "valid"]),
        "data access",
    )
    require(0 < ev["n_params"] <= cfg["max_params"], "parameter limit")
    if cfg.get("require_isolation"):
        require(
            ev["isolation"].startswith("landlock") and "seccomp" in ev["isolation"], "isolation"
        )
    rows = ev["per_seed"]
    require([s["seed"] for s in rows] == seeds, "seed order")
    if not final:
        for d in [ev, *rows]:
            require(not any(k.startswith("test") for k in d), "test data leaked into search")
    scores = []
    preds = []
    ablations = []
    for r in rows:
        for split in ["valid", "test"] if final else ["valid"]:
            m = msa_metrics(r[split + "_pred"], ev[split + "_labels"])
            close(m, r[split], f"seed {r['seed']} {split} metrics")
            score = objective(m, cfg["objective"])
            close(score, r["score" if split == "valid" else "test_score"], split + " score")
        trace = r["trace"]
        require(len(trace) == r["epochs_run"] <= cfg["max_epochs"], "epoch count")
        require([step["epoch"] for step in trace] == list(range(1, len(trace) + 1)), "epoch order")
        best = max(trace, key=lambda step: step["score"])
        require(best["epoch"] == r["best_epoch"] and best["score"] == r["score"], "best checkpoint")
        scores.append(r["score"])
        p = np.array(r["valid_pred"])
        drops = {k: np.array(v) for k, v in r["ablation_pred"].items()}
        preds.append((p, drops))
        ablations.append(diagnostics.ablation_report(p, drops, np.array(ev["valid_labels"])))
    for key, stat in [("mean", np.mean), ("std", np.std)]:
        close(float(stat(scores)), ev["score_" + key], key + " of scores")
        close(aggregate([r["valid"] for r in rows], stat), ev["valid_" + key], "valid " + key)
        if final:
            close(
                float(stat([r["test_score"] for r in rows])),
                ev["test_score_" + key],
                "test score " + key,
            )
            close(aggregate([r["test"] for r in rows], stat), ev["test_" + key], "test " + key)
    close(scores, ev["scores"], "score list")
    ablation = {k: aggregate([a[k] for a in ablations]) for k in ablations[0]}
    close(ablation, ev["diagnostics"]["modality_ablation"], "ablation")
    if data is not None:
        require(np.array_equal(ev["valid_labels"], data["valid"]["label"]), "ground truth")
        require(np.array_equal(ev["valid_groups"], data["valid"]["group"]), "validation groups")
        recomputed = diagnostics.summarize(data["train"], data["valid"], rows, preds)
        close(recomputed, ev["diagnostics"], "diagnostics", 1e-6)


def check_policy(archive, cfg):
    nodes = archive.nodes
    if cfg.get("proposal_study") in ("edit", "v3", "uniform"):
        from proposals.policy import view_for_meta

        nodes = [nodes[0], *view_for_meta(nodes[1:])]
    elif "reliability" in cfg:
        from reliability.feedback import policy_nodes

        nodes = [nodes[0], *policy_nodes(nodes[1:])]
    folder = archive.run / "strategies"
    records = read_lines(folder / "strategy_log.jsonl")
    scfg = cfg["meta"]
    every = scfg["every"]
    active = scfg["enabled"]
    mode = cfg["improver"]["feedback"]
    require(
        len(records) == ((len(nodes) - 1) // every if active else 0), "number of policy windows"
    )
    docs = [(folder / "v0.md").read_text(encoding="utf-8")]
    stats = []
    base = None
    for version, record in enumerate(records):
        start, end = 1 + version * every, (version + 1) * every
        window = nodes[start : end + 1]
        require(record["first"] == start and record["last"] == end, "window boundaries")
        cur, table, inc, rollback, reason = assess(stats, version, base, window, scfg)
        for k, v in cur.items():
            close(v, record[k], f"v{version}.{k}")
        close(table, record["table"], "policy comparison")
        close(cur, record["stats"], "raw window state")
        close(table[inc]["decayed_score"], record["incumbent_score"], "decayed score")
        require(
            record["reverted"] == rollback
            and record["incumbent"] == inc
            and record["reason"] == reason,
            "rollback",
        )
        stats.append(cur)
        if end == len(nodes) - 1:
            require(record["event"] == "close" and record["next_version"] is None, "unused policy")
            break
        step = version + 1
        require(record["event"] == "update" and record["next_version"] == step, "policy transition")
        ex = read_json(folder / f"v{step}_meta_exchange.json")
        prompt = build_meta_prompt(
            {"version": inc, "text": docs[inc]}, table, reason, window, nodes[1 : end + 1], mode
        )
        require(ex["system"] == SYSTEM_META and ex["prompt"] == prompt, "policy input")
        require(
            exchange_markdown(ex) == (folder / f"v{step}_meta_exchange.md").read_text(),
            "meta transcript",
        )
        new = parse_strategy(clean_response(ex["response"]))
        docs.append(new or docs[inc])
        require(record["parse_ok"] == (new is not None), "policy fallback")
        require(
            (folder / f"v{step}.md").read_text() == docs[-1], "policy text not derived from reply"
        )
        base = inc
    if active and (len(nodes) - 1) % every:
        tail = nodes[1 + len(records) * every :]
        saved = read_json(folder / "partial_window.json")
        for key, value in window_stats(tail, scfg).items():
            close(value, saved[key], f"partial.{key}")
    return docs


def check_proposal(archive, node, cfg, docs):
    if cfg.get("proposal_study") in ("edit", "v3", "uniform"):
        from proposals.check import check_trial

        return check_trial(archive, node, cfg, docs)
    i, pid = node["id"], node["parent_id"]
    folder, pfolder = archive.folder(i), archive.folder(pid)
    parent = archive.nodes[pid]
    n_hist = cfg["loop"]["history_len"]
    history = archive.nodes[max(1, i - n_hist) : i]
    strategy = docs[node["strategy_version"]]
    parent_eval = read_json(pfolder / "eval.json")
    if "reliability" in cfg:
        if cfg.get("proposal_study") == "gate":
            from proposals.policy import adjusted_strategy as proposal_strategy
        else:
            from reliability.feedback import proposal_strategy

        strategy = proposal_strategy(strategy, parent, parent_eval, archive.nodes[1:i], cfg)
    prompt = build_proposal_prompt(
        parent,
        (pfolder / "recipe.py").read_text(),
        parent_eval,
        history,
        archive.lineage(pid),
        strategy,
        cfg["improver"]["feedback"],
        cfg["eval"]["max_params"],
    )
    messages = read_json(folder / "exchanges.json")
    require(
        len(messages) == 1 + node["n_repairs"] <= 1 + cfg["loop"]["max_repairs"], "repair count"
    )
    for j, msg in enumerate(messages):
        kind = "repair" if j else "propose"
        require(
            msg["kind"] == kind and msg["system"] == SYSTEM_PROPOSE and msg["prompt"] == prompt,
            f"#{i} {kind} prompt",
        )
        require(exchange_markdown(msg) == (folder / f"llm_{j}_{kind}.md").read_text(), "transcript")
        meta, code, err = parse_response(clean_response(msg["response"]))
        failed = j + 1 < len(messages)
        require(
            code == (folder / (f"failed_{j}.py" if failed else "recipe.py")).read_text(),
            f"#{i} generated code",
        )
        ev = read_json(folder / (f"failed_{j}.json" if failed else "eval.json"))
        if failed:
            require(
                ev["status"] == "error" and ev["error_type"] == node["attempt_errors"][j],
                "repair trigger",
            )
            prompt = build_repair_prompt(
                code or msg["response"][-16000:], meta, f"{ev['error_type']}: {ev['error']}"
            )
        else:
            require(all(node[k] == v for k, v in meta.items()), "metadata")
        if err:
            require(ev.get("error_type") == "ParseError", "failed response accepted")
        elif not static_check(code)[0]:
            require(ev.get("error_type") == "StaticViolation", "static violation not rejected")
    return messages


def audit(run, with_data=False, include_final=True):
    cfg, s, archive = verify_run(run)
    launch = read_json(run / "launch.json")
    robust = "reliability" in cfg
    if robust:
        from reliability.feedback import code_changes
        from reliability.gate import RULE, fingerprint, paired_decision
        from reliability.search import extension_sources

        if "proposal_study" in cfg:
            from proposals.driver import sources, validate_conditions

            arm = validate_conditions(cfg)
            require(launch["proposal_sources"] == sources(arm), "edit control sources")
        else:
            require(cfg["reliability"] == RULE, "reliability rules")
        require(launch["reliability_sources"] == extension_sources(), "reliability sources")
        seen = {}
    docs = check_policy(archive, cfg)
    require(s["n_strategy_versions"] == len(docs), "strategy count")
    require(sha256_file(run / "strategies/v0.md") == launch["strategy_sha256"], "initial strategy")
    require(sha256_file(archive.folder(0) / "recipe.py") == launch["baseline_sha256"], "baseline")
    require(sha256_file(run / "config.yaml") == launch["config_sha256"], "config snapshot")
    data = load_splits(cfg["data"]["path"]) if with_data else None
    rng = random.Random(cfg["seed"])
    random_control = cfg["improver"]["type"] == "random" and "proposal_study" not in cfg
    generator = RandomImprover(cfg["search_space"], cfg["seed"]) if random_control else None
    children = Counter()
    accepted = []
    messages = [read_json(run / f"strategies/v{i}_meta_exchange.json") for i in range(1, len(docs))]
    for i, n in enumerate(archive.nodes):
        folder = archive.folder(i)
        ev = read_json(folder / "eval.json")
        code = (folder / "recipe.py").read_text()
        require(n["id"] == i, "id")
        if ev["status"] == "ok":
            check_evaluation(
                ev, cfg["eval"], cfg["eval"]["seeds"], n["artifacts"]["recipe.py"], data
            )
            require(ev["source_sha256"] == launch["dataset_sha256"], "data fingerprint")
            require(static_check(code)[0], "code should have been blocked")
            close(ev["score_mean"], n["score"], "mean score")
            close(ev["score_std"], n["score_std"], "score variability")
            close(
                ev["diagnostics"]["train_valid_gap"]["acc2_gap"], n["acc2_gap"], "gap in feedback"
            )
        else:
            require(i > 0 and n["status"] == "invalid" and n["score"] is None, "invalid trial")
            require(n["error_type"] == ev["error_type"], "failure type")
        if not i:
            require(n["parent_id"] is None and n["status"] == "accepted", "root")
            if robust:
                seen[fingerprint(ev)] = 0
            accepted.append(n)
            continue
        if random_control:
            parent = accepted[0]
            generated = generator.propose(parent, (archive.folder(0) / "recipe.py").read_text())
            require(generated.code == code and not n["n_repairs"], "random draw")
        else:
            max_score = max(a["score"] for a in accepted)
            weights = [
                math.exp((a["score"] - max_score) / cfg["loop"]["parent_tau"])
                / (1 + children[a["id"]])
                for a in accepted
            ]
            parent = rng.choices(accepted, weights=weights, k=1)[0]
            messages.extend(check_proposal(archive, n, cfg, docs))
        version = (i - 1) // cfg["meta"]["every"] if cfg["meta"]["enabled"] else 0
        require(version == n["strategy_version"], "policy applied to wrong round")
        pid = parent["id"]
        require(
            n["parent_id"] == pid and n["parent_score"] == parent["score"], f"#{i} sampled parent"
        )
        children[pid] += 1
        patch = diff_recipe((archive.folder(pid) / "recipe.py").read_text(), code, pid, i)
        require(patch == (folder / "diff.patch").read_text(), f"#{i} diff")
        if ev["status"] == "ok":
            delta = n["score"] - parent["score"]
            if robust:
                base = read_json(archive.folder(pid) / "eval.json")
                expected = paired_decision(base, ev, seen, cfg["loop"], cfg["reliability"])
                for key, value in expected.items():
                    close(value, n[key], f"#{i} paired decision {key}")
                edits = code_changes((archive.folder(pid) / "recipe.py").read_text(), code)
                require(n["changes"] == edits, f"#{i} actual edit")
                seen.setdefault(expected["prediction_sha256"], i)
                if n["status"] == "accepted":
                    accepted.append(n)
                continue
            se = math.hypot(n["score_std"], parent["score_std"]) / math.sqrt(len(ev["seeds"]))
            threshold = max(cfg["loop"]["accept_min_delta"], cfg["loop"]["accept_k"] * se)
            close([delta, se, threshold], [n["delta"], n["se"], n["threshold"]], f"#{i} threshold")
            require(
                n["status"] == ("accepted" if delta > threshold else "rejected"), f"#{i} selection"
            )
            if n["status"] == "accepted":
                accepted.append(n)
    counts = Counter(n["status"] for n in archive.nodes[1:])
    for status in ("accepted", "rejected", "invalid"):
        require(counts[status] == s["n_" + status], "summary count")
    close(s["best_score"], archive.best()["score"], "best score")
    close(s["baseline_score"], archive.nodes[0]["score"], "root score")
    require(len(messages) == s["llm_usage"]["calls"], "model calls")
    call_counts = Counter()
    for msg in messages:
        kind = msg["kind"]
        expected_seed = (
            cfg["seed"] * 1000003
            + call_counts[kind] * 3
            + {"propose": 0, "repair": 1, "meta": 2}[kind]
        ) % (2**31 - 1)
        require(msg["seed"] == expected_seed, "LLM sampling seed")
        call_counts[kind] += 1
    for key in ("prompt_tokens", "completion_tokens"):
        require(sum(m[key] for m in messages) == s["llm_usage"].get(key, 0), key)
    n_final = 0
    if include_final and (run / "selection.json").exists():
        choice = read_json(run / "selection.json")
        final = read_json(run / "final_test.json")
        require(choice["summary_sha256"] == sha256_file(run / "summary.json"), "search choice")
        require(final["selection_sha256"] == sha256_file(run / "selection.json"), "final seal")
        require(final["status"] == "complete" and final["seeds"] == choice["seeds"], "final status")
        require(set(map(int, final["results"])) == set(choice["nodes"]), "final coverage")
        validate_seeds(final["seeds"])
        require(not (set(final["seeds"]) & set(cfg["eval"]["seeds"])), "seed overlap")
        for i in choice["nodes"]:
            require(archive.nodes[i]["status"] != "invalid", "ineligible test node")
            path = run / f"final/{i:04d}/eval.json"
            row = final["results"][str(i)]
            require(sha256_file(path) == row["eval_sha256"], "final artifact")
            ev = read_json(path)
            digest = archive.nodes[i]["artifacts"]["recipe.py"]
            require(choice["recipes"][f"nodes/{i:04d}/recipe.py"] == digest, "final recipe")
            check_evaluation(ev, cfg["eval"], final["seeds"], digest, data, final=True)
            require(all(v == ev[k] for k, v in row.items() if k != "eval_sha256"), "final summary")
            n_final += 1
    return {
        "run": run.name,
        "nodes": len(archive.nodes),
        "versions": len(docs),
        "messages": len(messages),
        "final": n_final,
        "checked_data": with_data,
        "source_changes": [
            name for name, h in launch["source"].items() if sha256_file(ROOT / name) != h
        ],
    }


def retrain(run, ids, atol):
    cfg, _, archive = verify_run(run)
    checked = []
    for i in ids:
        folder = archive.folder(i)
        old = read_json(folder / "eval.json")
        require(old["status"] == "ok", f"#{i} was invalid")
        with tempfile.TemporaryDirectory() as tmp:
            new = run_evaluator(
                folder / "recipe.py",
                run / "config.yaml",
                Path(tmp) / "eval.json",
                seeds=cfg["eval"]["seeds"],
                timeout=cfg["eval"]["timeout"],
            )
        require(new["status"] == "ok", new.get("error", "error in replay"))
        close(old["scores"], new["scores"], "retrained scores", atol)
        close(old["diagnostics"], new["diagnostics"], "retrained diagnostics", atol)
        for a, b in zip(old["per_seed"], new["per_seed"], strict=True):
            for k in ("valid_pred", "ablation_pred", "trace"):
                close(a[k], b[k], f"#{i} seed {a['seed']} {k}", atol)
        checked.append(i)
        print(
            f"Reproduced #{i} across {len(new['seeds'])} seeds (absolute tolerance {atol})",
            flush=True,
        )
    return checked


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument(
        "--with-data",
        action="store_true",
        help="Also refit train-only probes and verify validation labels",
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--retrain", nargs="+", type=int)
    group.add_argument("--retrain-lineage", action="store_true")
    group.add_argument("--retrain-all", action="store_true")
    parser.add_argument("--atol", type=float, default=1e-6)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    paths = [p.resolve() for p in args.runs]
    out = args.out.resolve() if args.out else None
    os.chdir(ROOT)
    records = []
    for run in paths:
        with threadpool_limits(limits=1):
            record = audit(run, args.with_data)
        print(f"Verified {record}", flush=True)
        ids = args.retrain or []
        if args.retrain_lineage:
            ids = read_json(run / "summary.json")["best_lineage"]
        if args.retrain_all:
            ids = [n["id"] for n in read_lines(run / "archive.jsonl") if n["status"] != "invalid"]
        if ids:
            record["retrained"] = retrain(run, ids, args.atol)
            record["absolute_tolerance"] = args.atol
        records.append(record)
    if out:
        write_json(out, records)


if __name__ == "__main__":
    main()
