"""Robust search, sharing the original evaluator, proposal/repair loop and policy manager."""

from __future__ import annotations

import random

from loop import baseline_node, init_run, restore, summary, try_proposal
from rsi.archive import Archive
from rsi.config import ROOT, read_json, sha256_file, write_json
from rsi.improver import LLMImprover
from rsi.llm_client import ChatClient
from rsi.meta import StrategyManager
from rsi.sandbox import protected_hashes

from .feedback import code_changes, policy_nodes, proposal_strategy
from .gate import RULE, fingerprint, paired_decision


def extension_sources():
    """Include the new decision and prompt logic in the recorded code identity."""
    names = (
        "analysis/paired.py",
        "reliability/gate.py",
        "reliability/feedback.py",
        "reliability/search.py",
    )
    return {name: sha256_file(ROOT / name) for name in names}


def search(cfg, run, *, resume=False, client_factory=ChatClient):
    if (
        cfg["reliability"] != RULE
        or cfg["eval"]["objective"] != "acc2_f1"
        or len(cfg["eval"]["seeds"]) <= RULE["pilot_size"]
        or cfg["improver"] != {"type": "llm", "feedback": "full"}
    ):
        raise ValueError("This protocol needs paired seeds and full LLM feedback")
    initial, code, locks, launch = init_run(cfg, run, False, resume)
    if not resume:
        launch["reliability_sources"] = extension_sources()
        write_json(run / "launch.json", launch)
    rng = random.Random(cfg["seed"])
    archive = Archive(run)
    client = client_factory(cfg["llm"], cfg["search_space"], cfg["seed"])
    improver = LLMImprover(client, "full", cfg["eval"]["max_params"])
    policy = StrategyManager(cfg["meta"], client, initial, run / "strategies", "full")
    if resume:
        restore(archive, policy, rng, improver, client, cfg)

    def check():
        if (
            protected_hashes() != locks
            or extension_sources() != launch["reliability_sources"]
            or read_json(run / "protected_hashes.json") != locks
            or sha256_file(run / "config.yaml") != launch["config_sha256"]
            or read_json(run / "launch.json") != launch
        ):
            write_json(run / "violation.json", {"completed_nodes": len(archive.nodes)})
            raise RuntimeError("Search inputs or validation rules changed")

    check()
    if not archive.nodes:
        baseline_node(cfg, archive, code)
    seen = {fingerprint(read_json(archive.folder(0) / "eval.json")): 0}
    for node in archive.nodes[1:]:
        if node["status"] != "invalid":
            seen.setdefault(node["prediction_sha256"], node["id"])

    for i in range(len(archive.nodes), cfg["loop"]["iterations"] + 1):
        check()
        past = archive.nodes[1:]
        policy.maybe_update(i, policy_nodes(past))
        parent = archive.select_parent(rng, cfg["loop"]["parent_tau"])
        pid = parent["id"]
        archive.verify_node(pid)
        folder = archive.folder(pid)
        parent_code = (folder / "recipe.py").read_text(encoding="utf-8")
        ev = read_json(folder / "eval.json")
        strategy = proposal_strategy(policy.text, parent, ev, past, cfg)
        length = cfg["loop"]["history_len"]
        prop = improver.propose(
            parent,
            parent_code,
            ev,
            past[-length:] if length else [],
            archive.lineage(pid),
            strategy,
        )
        check()
        node = try_proposal(cfg, improver, archive, i, parent, parent_code, prop, policy)
        if node["status"] != "invalid":
            result = read_json(archive.folder(i) / "eval.json")
            node.update(paired_decision(ev, result, seen, cfg["loop"], cfg["reliability"]))
            node["changes"] = code_changes(
                parent_code, (archive.folder(i) / "recipe.py").read_text()
            )
            seen.setdefault(node["prediction_sha256"], i)
        check()
        archive.add(node)
        why = node.get("feedback", {}).get("blocked", node["error_type"])
        print(
            f"#{i} <- #{pid} v{policy.version} {node['status']} S={node['score']} "
            f"blocked={why} repairs={node['n_repairs']} best=#{archive.best()['id']}",
            flush=True,
        )
    policy.finalize(policy_nodes(archive.nodes[1:]))
    check()
    for i in range(len(archive.nodes)):
        archive.verify_node(i)
    result = summary(archive, launch, policy, client, True)
    write_json(run / "summary.json", result)
    print(f"Sealed {run} • best lineage {result['best_lineage']}", flush=True)
    return result
