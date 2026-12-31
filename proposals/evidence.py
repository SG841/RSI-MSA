"""Validation-only mechanisms and checks of generation transcripts."""

from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

import numpy as np

from audit import close, require
from proposals.pilot import CODES, PILOT, recipe
from proposals.study import ARMS, BASE, roster
from reliability.gate import flips, predictions
from rsi.archive import Archive, read_lines
from rsi.config import ROOT, read_json, sha256_file, write_json

SERVICE = ROOT / "evidence/proposal_service.json"


def detail(run):
    mask = read_json(ROOT / "evidence/validation_subsets.json")
    ar = Archive(run)
    results = {}
    for node in ar.nodes[1:]:
        if node["status"] != "accepted":
            continue
        i = node["id"]
        for pid in sorted({0, node["parent_id"]}):
            src, dst = [read_json(ar.folder(j) / "eval.json") for j in (pid, i)]
            y = np.asarray(src["valid_labels"])
            a, b = predictions(src), predictions(dst)
            require(
                src["valid_labels"] == dst["valid_labels"] and len(y) == mask["n"], "case labels"
            )
            groups = {}
            for name, subset in mask["indices"].items():
                m = np.isin(np.arange(len(y)), subset) & (y != 0)
                if not m.any():
                    continue
                for ev, p in ((src, a), (dst, b)):
                    close(
                        float(((p[:, m] > 0) == (y[m] > 0)).mean()),
                        ev["diagnostics"]["subsets"][name]["acc2_non0"],
                        "probe membership",
                    )
                groups[name] = flips(y, a, b, m)
            results[f"{pid}-{i}"] = groups
    return results


def counts(root):
    arms = {}
    for arm in ARMS:
        calls = Counter()
        for group, _, path in roster(root):
            if group != arm:
                continue
            s = read_json(path / "summary.json")
            calls.update(
                {
                    k: s["llm_usage"].get(k, 0)
                    for k in ("calls", "prompt_tokens", "completion_tokens")
                }
            )
            updates = [
                n
                for n in read_lines(path / "strategies/strategy_log.jsonl")
                if n["event"] == "update"
            ]
            calls.update(
                updates=len(updates),
                epochs=s["completed_epochs"],
                reverts=sum(r["reverted"] for r in updates),
                parse_fallback=sum(not r["parse_ok"] for r in updates),
            )
        arms[arm] = dict(calls)
    partial = read_json(ROOT / "evidence/proposal_interrupted.tar.json")
    require(
        sha256_file(ROOT / "evidence/proposal_interrupted.tar.xz") == partial["sha256"],
        "partial batch",
    )
    probe = read_json(root / "v3_s0/proposal_probe/report.json")
    raw = list((root / "v3_s0/proposal_probe/requests").glob("*.json"))
    require(len(raw) == probe["requests"] == 78, "probe call count")
    total = sum(v["calls"] for v in arms.values()) + len(raw) + partial["responses_before_restart"]
    return dict(
        arms=arms,
        before_restart=partial["responses_before_restart"],
        extra=len(raw),
        probe_tokens=sum(
            read_json(p)[k] for p in raw for k in ("prompt_tokens", "completion_tokens")
        ),
        total=total,
    )


def run(root, log=None, out=None):
    import hashlib

    checks = read_json(PILOT / "preflight.json")
    require([item["op"] for item in checks] == CODES, "all isolated recipes")
    for item in checks:
        require(
            hashlib.sha256(recipe(item["op"]).encode()).hexdigest() == item["hash"], "preflight"
        )
    summary = counts(root)
    if log:
        http = Counter(re.findall(r'POST /v1/chat/completions HTTP/1.1" (\d+)', log.read_text()))
        require(http == {"200": summary["total"]}, "HTTP accounting")
        write_json(
            SERVICE,
            {
                "accounting": summary,
                "http": dict(http),
                "log": sha256_file(log),
                "weights": sha256_file(ROOT / "configs/qwen35-sha256.json"),
                "backend": "vLLM 0.22.0+cu129",
                "model": "Qwen3.5-9B",
                "gpu": "1 H100 80GB",
                "max_num_seqs": 10,
                "gpu_memory_utilization": 0.305,
            },
        )
    recorded = read_json(SERVICE)
    require(
        summary == recorded["accounting"] and recorded["http"] == {"200": summary["total"]},
        "server accounting",
    )
    require(
        recorded["weights"] == sha256_file(ROOT / "configs/qwen35-sha256.json"), "frozen weights"
    )
    if out:
        write_json(
            out / "subsets.json", {p.name: detail(p) for a, _, p in roster(root) if a == "v3"}
        )
    print("Verified server accounting", summary["total"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=BASE)
    p.add_argument("--record-log", type=Path)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    run(a.root, a.record_log, a.out)
