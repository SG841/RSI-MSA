"""Third study. Reuse the immutable training and parent/repair routines from the original."""

from __future__ import annotations

import random
import time

from loop import baseline_node, init_run, restore, summary, try_proposal
from proposals.library import BASELINE
from proposals.policy import PRIOR, Chooser, adjusted_strategy, view_for_meta
from reliability.feedback import code_changes, policy_nodes
from reliability.gate import RULE, fingerprint, paired_decision
from reliability.search import extension_sources
from rsi.archive import Archive
from rsi.config import ROOT, read_json, sha256_file, write_json
from rsi.improver import LLMImprover
from rsi.llm_client import ChatClient
from rsi.meta import StrategyManager
from rsi.sandbox import protected_hashes

STRUCTURED = ("edit", "v3", "uniform")
RELAXED = ("gate", "v3", "uniform")
STRICT = (0.30, 1.0)
LOOSE = (0.20, 0.65)


def sources(arm):
    paths = [
        "proposals/driver.py",
        "proposals/library.py",
        "proposals/policy.py",
        "proposals/template.py",
    ]
    if arm in ("edit", "v3"):
        paths.append(str(PRIOR.relative_to(ROOT)))
    return {p: sha256_file(ROOT / p) for p in paths}


def rule_for(arm):
    return RULE | {"min_weak_net": -3 if arm in RELAXED else 0}


def validate_conditions(cfg):
    arm = cfg["proposal_study"]
    settings = cfg["loop"]
    if (
        arm not in (*STRUCTURED, "gate")
        or cfg["reliability"] != rule_for(arm)
        or (settings["accept_min_delta"], settings["accept_k"])
        != (LOOSE if arm in RELAXED else STRICT)
        or cfg["eval"]["objective"] != "acc2_f1"
        or len(cfg["eval"]["seeds"]) <= RULE["pilot_size"]
        or cfg["meta"]["enabled"] != (arm != "uniform")
        or cfg["improver"]["feedback"] != "full"
        or cfg["improver"]["type"] != ("random" if arm == "uniform" else "llm")
    ):
        raise ValueError("Unexpected edit or gate assignment")
    return arm


def search(cfg, run, *, resume=False, client_factory=ChatClient):
    arm = validate_conditions(cfg)
    initial, code, locks, launch = init_run(cfg, run, False, resume)
    if code != BASELINE:
        raise ValueError("All conditions start from the original model")
    if not resume:
        launch["reliability_sources"] = extension_sources()
        launch["proposal_sources"] = sources(arm)
        write_json(run / "launch.json", launch)
    rng = random.Random(cfg["seed"])
    ar = Archive(run)
    client = (
        None if arm == "uniform" else client_factory(cfg["llm"], cfg["search_space"], cfg["seed"])
    )
    gen = (
        Chooser(client, cfg)
        if arm in STRUCTURED
        else LLMImprover(client, "full", cfg["eval"]["max_params"])
    )
    meta = StrategyManager(cfg["meta"], client, initial, run / "strategies", "full")
    history_view = view_for_meta if arm in STRUCTURED else policy_nodes
    if resume:
        if client:
            restore(ar, meta, rng, gen, client, cfg)
        else:
            # Uniform edits have their own round-indexed RNG. Only the parent RNG is sequential.
            for i in range(len(ar.nodes)):
                ar.verify_node(i)
                if i:
                    rng.random()
            partial = ar.folder(len(ar.nodes))
            if partial.exists():
                partial.rename(run / f"interrupted-{partial.name}-{time.time_ns()}")

    def check():
        if (
            protected_hashes() != locks
            or extension_sources() != launch["reliability_sources"]
            or sources(arm) != launch["proposal_sources"]
            or read_json(run / "protected_hashes.json") != locks
            or read_json(run / "launch.json") != launch
            or sha256_file(run / "config.yaml") != launch["config_sha256"]
        ):
            write_json(run / "violation.json", {"completed_nodes": len(ar.nodes)})
            raise RuntimeError("Experiment inputs, proposal logic or scoring changed")

    check()
    if not ar.nodes:
        baseline_node(cfg, ar, code)
    seen = {fingerprint(read_json(ar.folder(0) / "eval.json")): 0}
    for n in ar.nodes[1:]:
        if n["status"] != "invalid":
            seen.setdefault(n["prediction_sha256"], n["id"])
    for i in range(len(ar.nodes), cfg["loop"]["iterations"] + 1):
        check()
        past = ar.nodes[1:]
        meta.maybe_update(i, history_view(past))
        parent = ar.select_parent(rng, cfg["loop"]["parent_tau"])
        pid = parent["id"]
        ar.verify_node(pid)
        parent_code = (ar.folder(pid) / "recipe.py").read_text()
        before = read_json(ar.folder(pid) / "eval.json")
        if arm in STRUCTURED:
            prop = gen.propose(parent, parent_code, before, past, meta.text)
        else:
            k = cfg["loop"]["history_len"]
            strategy = adjusted_strategy(meta.text, parent, before, past, cfg)
            prop = gen.propose(
                parent, parent_code, before, past[-k:] if k else [], ar.lineage(pid), strategy
            )
        check()
        node = try_proposal(cfg, gen, ar, i, parent, parent_code, prop, meta)
        if node["status"] != "invalid":
            after = read_json(ar.folder(i) / "eval.json")
            node.update(paired_decision(before, after, seen, cfg["loop"], cfg["reliability"]))
            node["changes"] = code_changes(parent_code, (ar.folder(i) / "recipe.py").read_text())
            seen.setdefault(node["prediction_sha256"], i)
        check()
        ar.add(node)
        reason = node.get("feedback", {}).get("blocked", node["error_type"])
        print(
            f"#{i} <- #{pid} v{meta.version} {node['status']} {node.get('op', 'raw')} "
            f"S={node['score']} blocked={reason} best=#{ar.best()['id']}",
            flush=True,
        )
    meta.finalize(history_view(ar.nodes[1:]))
    check()
    for i in range(len(ar.nodes)):
        ar.verify_node(i)
    result = summary(ar, launch, meta, client, True)
    write_json(run / "summary.json", result)
    print(f"Sealed {run.name} {result['best_lineage']}", flush=True)
    return result
