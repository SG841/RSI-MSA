"""Paired policy-text intervention at fixed archived states. No access to test data."""

from __future__ import annotations

import argparse
import ast
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from audit import check_evaluation, close, require
from final_test import verify_run
from loop import try_proposal
from rsi.archive import Archive, decision, inventory, read_lines
from rsi.config import ROOT, read_json, sha256_file, write_json, write_text
from rsi.improver import LLMImprover
from rsi.llm_client import ChatClient, clean_response
from rsi.prompts import build_proposal_prompt, parse_response
from rsi.sandbox import protected_hashes


def tree(code):
    try:
        return ast.dump(ast.parse(code)) if code.strip() else None
    except (ValueError, SyntaxError):
        return None


def arm(run, out, cfg, source, i, version, label, verify):
    """Replay the identical history and seeds, swapping only the strategy document."""
    n = source.nodes[i]
    orig = read_json(source.folder(i) / "exchanges.json")[0]
    parent = source.nodes[n["parent_id"]]
    pf = source.folder(parent["id"])
    code = (pf / "recipe.py").read_text()
    ev = read_json(pf / "eval.json")
    lineage = source.lineage(parent["id"])
    history = source.nodes[max(1, i - cfg["loop"]["history_len"]) : i]
    live_doc = (run / f"strategies/v{n['strategy_version']}.md").read_text()
    doc = (run / f"strategies/v{version}.md").read_text()
    mode = cfg["improver"]["feedback"]
    args = parent, code, ev, history, lineage, doc
    prompt = build_proposal_prompt(*args, mode, cfg["eval"]["max_params"])
    tag = "## STRATEGY\n"
    swapped = orig["prompt"].replace(tag + live_doc.strip(), tag + doc.strip(), 1)
    require(prompt == swapped, "intervention changed more than the strategy")
    dst = out / label
    if not (dst / "config.yaml").exists() and not verify:
        write_text(dst / "config.yaml", (run / "config.yaml").read_text())
    require(sha256_file(dst / "config.yaml") == sha256_file(run / "config.yaml"), "probe config")
    archive = Archive(dst)
    folder = archive.folder(i)
    if not (folder / "node.json").exists() and not verify:
        if folder.exists():
            folder.rename(dst / f"interrupted-{i:04d}-{time.time_ns()}")
        client = ChatClient(cfg["llm"], cfg["search_space"], cfg["seed"])
        if client.client is None:
            # The procedural mock consumes a separate RNG in each proposal.
            for j in range(1, i):
                before = read_json(source.folder(j) / "exchanges.json")[0]
                client._mock("propose", before["prompt"])
        client.counter["propose"] = i - 1
        client.counter["repair"] = i - 1
        op = LLMImprover(client, mode, cfg["eval"]["max_params"])
        prop = op.propose(*args)
        node = try_proposal(
            cfg, op, archive, i, parent, code, prop, SimpleNamespace(version=version)
        )
        node.update(artifacts=inventory(folder), source_summary=sha256_file(run / "summary.json"))
        write_json(folder / "node.json", node)
    record = read_json(folder / "node.json")
    require(
        record["artifacts"] == inventory(folder) and record["strategy_version"] == version,
        "arm files",
    )
    require(record["source_summary"] == sha256_file(run / "summary.json"), "probe source changed")
    require(record["parent_id"] == parent["id"] and record["id"] == i, "arm parent")
    ex = read_json(folder / "exchanges.json")
    require(ex[0]["prompt"] == prompt and ex[0]["system"] == orig["system"], "arm prompt")
    require(ex[0]["seed"] == orig["seed"], "proposal seed")
    if len(ex) > 1:
        require(ex[1]["seed"] == (orig["seed"] + 1) % (2**31 - 1), "repair seed")
    candidate = (folder / "recipe.py").read_text()
    require(candidate == parse_response(clean_response(ex[-1]["response"]))[1], "arm code")
    metrics = read_json(folder / "eval.json")
    if metrics["status"] == "ok":
        check_evaluation(
            metrics, cfg["eval"], cfg["eval"]["seeds"], record["artifacts"]["recipe.py"]
        )
    for k, v in decision(parent, metrics, cfg["loop"]).items():
        close(v, record[k], "arm " + k)
    require(read_json(run / "protected_hashes.json") == protected_hashes(), "evaluation lock")
    summary = {
        k: record[k]
        for k in ("status", "score", "delta", "n_repairs", "category", "epochs", "eval_time")
    }
    summary.update(
        calls=len(ex),
        tokens=sum(m["prompt_tokens"] + m["completion_tokens"] for m in ex),
        llm_seconds=sum(m["seconds"] for m in ex),
        recipe=record["artifacts"]["recipe.py"],
    )
    return summary, tree(candidate)


def probe(run, out, verify=False):
    cfg, _, archive = verify_run(run)
    if cfg["improver"] != {"type": "llm", "feedback": "full"} or not cfg["meta"]["enabled"]:
        raise ValueError("Use the full condition")
    pairs = []
    for event in read_lines(run / "strategies/strategy_log.jsonl"):
        if event["event"] != "update":
            continue
        i = event["last"] + 1
        version = event["next_version"]
        ref = (archive.folder(i) / "recipe.py").read_text()
        current, tc = arm(run, out, cfg, archive, i, version, "current", verify)
        initial, ti = arm(run, out, cfg, archive, i, 0, "initial", verify)
        row = {
            "id": i,
            "parent_id": archive.nodes[i]["parent_id"],
            "version": version,
            "current": current,
            "initial": initial,
            "original_reproduced": current["recipe"] == archive.nodes[i]["artifacts"]["recipe.py"],
            "original_ast_equal": tc == tree(ref) if tc and tree(ref) else None,
            "ast_changed": ti != tc if ti and tc else None,
            "paired_gain": current["delta"] - initial["delta"]
            if (current["status"] != "invalid" and initial["status"] != "invalid")
            else None,
        }
        pairs.append(row)
        print(
            f"{run.name} #{i} v{version} minus v0 = {row['paired_gain']}, AST changed={row['ast_changed']}",
            flush=True,
        )
    if verify:
        require(pairs == read_json(out / "pairs.json"), "paired results")
    else:
        write_json(out / "pairs.json", pairs)
    return pairs


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--verify", action="store_true")
    a = parser.parse_args()
    src, dst = a.run.resolve(), a.out.resolve()
    os.chdir(ROOT)
    probe(src, dst, a.verify)
