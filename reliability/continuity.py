"""Compare saved messages across interrupted trials and the original full runs."""

from __future__ import annotations

import argparse
import hashlib
import json
import tarfile
from collections import Counter, defaultdict
from pathlib import Path

from audit import require
from reliability.memory import memory_roster
from reliability.study import DEFAULT_ROOT, roster
from rsi.config import ROOT, read_json, sha256_file, write_json


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def first_message(folder):
    return read_json(folder / "exchanges.json")[0]


def compare(left, right):
    return compare_messages(first_message(left), first_message(right))


def compare_messages(a, b):
    return {
        "seed": a["seed"],
        "same_seed": a["seed"] == b["seed"],
        "same_system": a["system"] == b["system"],
        "same_prompt": a["prompt"] == b["prompt"],
        "same_first_response": a["response"] == b["response"],
        "before_sha256": digest(a["response"]),
        "after_sha256": digest(b["response"]),
    }


def compare_launches(root, historical):
    pairs = {}
    for seed in range(3):
        old_name = f"full_s{seed}" if seed else "full"
        new_name = f"legacy_s{seed}"
        first = Path("nodes/0001")
        pairs[new_name] = compare(historical / old_name / first, root / new_name / first)
    return pairs


def interrupted(root):
    rows = []
    for _, _, run in roster(root):
        for folder in sorted(run.glob("interrupted-*")):
            trial = folder.name.split("-")[1]
            item = {"run": run.name, "partial": folder.name, "node": int(trial)}
            if (folder / "exchanges.json").exists():
                item.update(compare(folder, run / "nodes" / trial))
                require(
                    item["same_seed"] and item["same_prompt"] and item["same_system"],
                    f"{run.name} changed initial request for interrupted #{trial}",
                )
            rows.append(item)
    return rows


def check_usage(root):
    recorded = read_json(ROOT / "evidence/reliability_service.json")
    require(
        recorded["model_hash_manifest"] == sha256_file(ROOT / "configs/qwen35-sha256.json"),
        "model manifest identity",
    )
    totals = defaultdict(Counter)
    for arm, _, run in roster(root) + memory_roster(root):
        summary = read_json(run / "summary.json")
        totals[arm].update(
            {k: summary["llm_usage"][k] for k in ("calls", "prompt_tokens", "completion_tokens")}
        )
        rows = (run / "archive.jsonl").read_text().splitlines()
        totals[arm].update(trials=len(rows) - 1, epochs=sum(json.loads(s)["epochs"] for s in rows))
    require(totals == recorded["completed_searches"], "recorded trial and token costs")
    partial = sum(len(read_json(p)) for p in root.glob("*/interrupted-*/exchanges.json"))
    require(partial == recorded["interrupted_initial_responses"], "responses on interrupted trials")
    calls = sum(v["calls"] for v in totals.values()) + partial
    require(recorded["chat_status_counts"] == {"200": calls}, "successful chat total")
    print(f"Accounted for {calls} responses, including {partial} outside the completed trials.")


def verify_saved(root):
    check_usage(root)
    record = read_json(ROOT / "evidence/reliability_checks.json")
    require(interrupted(root) == record["interrupted"], "interrupted request accounting")
    for name, checkpoint in record["before_restart"].items():
        data = (root / name / "archive.jsonl").read_bytes().splitlines(keepends=True)
        prefix = b"".join(data[: checkpoint["n"] + 1])
        require(hashlib.sha256(prefix).hexdigest() == checkpoint["archive_sha256"], name)
    old_archive = ROOT / "evidence/study.tar.xz"
    require(
        sha256_file(old_archive) == read_json(old_archive.with_suffix(".json"))["sha256"],
        "historical archive",
    )
    names = {
        f"{run}/nodes/0001/exchanges.json": f"legacy_s{seed}"
        for seed, run in enumerate(("full", "full_s1", "full_s2"))
    }
    compared = {}
    with tarfile.open(old_archive, "r|xz") as files:
        for entry in files:
            if entry.name in names:
                name = names[entry.name]
                original = json.loads(files.extractfile(entry).read())[0]
                compared[name] = compare_messages(
                    original, first_message(root / name / "nodes/0001")
                )
    require(compared == record["new_vs_original_first_request"], "historical first requests")
    for item in record["replay"]:
        require(
            sha256_file(root / item["source"] / "summary.json") == item["source_summary"],
            "replayed search identity",
        )
    print("Verified archived first requests, restart prefixes and identities of replay sources.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--historical", type=Path, default=Path("runs/_verified"))
    p.add_argument("--verify", action="store_true")
    p.add_argument("--out", type=Path, default=Path("analysis/output/reliability/continuity.json"))
    a = p.parse_args()
    if a.verify:
        verify_saved(a.root)
        raise SystemExit(0)
    write_json(
        a.out,
        {
            "new_vs_original_first_request": compare_launches(a.root, a.historical),
            "interrupted": interrupted(a.root),
        },
    )
