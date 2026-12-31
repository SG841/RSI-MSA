"""One-step, read-only comparisons. Nothing in this module writes to a search log."""

from __future__ import annotations

import argparse
import random
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

from audit import check_evaluation, close, require
from proposals.library import ACTIONS, menu, settings
from proposals.policy import SYSTEM, decode, make_prompt, pilot_table, table_lines
from proposals.study import BASE, FINAL, SEEDS, TRAIN
from reliability.diagnose import save_table
from rsi.archive import Archive
from rsi.config import ROOT, load_config, read_json, sha256_file, write_json, write_text
from rsi.llm_client import ChatClient, clean_response
from rsi.sandbox import run_evaluator

PROBE_SEEDS = list(range(3200, 3212))
POINTS = (1, 6, 11, 16, 21, 26)
COMPARISONS = (("ordered", "shuffled"), ("shuffled", "blind"), ("current", "initial"))


def cases(root, s, i):
    run = root / f"v3_s{s}"
    cfg = load_config(run / "config.yaml")
    ar = Archive(run)
    node = ar.nodes[i]
    pid = node["parent_id"]
    original = read_json(ar.folder(i) / "exchanges.json")[0]
    state = settings((ar.folder(pid) / "recipe.py").read_text())
    past = ar.nodes[1:i]
    offers = menu(state, past)
    ev = read_json(ar.folder(pid) / "eval.json")

    def text(ver):
        doc = (run / f"strategies/v{ver}.md").read_text()
        return make_prompt(cfg, ar.nodes[pid], ev, past, doc, state, offers, pilot_table())

    prompt = text(node["strategy_version"])
    require(prompt == original["prompt"] and original["system"] == SYSTEM, "reconstructed anchor")
    if i == 1:
        order = offers.copy()
        random.Random(4500 + s).shuffle(order)
        lines = table_lines(offers, pilot_table())
        by_id = {line.split()[0]: line for line in lines.splitlines()}
        shuffled = prompt.replace(lines, "\n".join(by_id[k] for k in order)).replace(
            "Scores are ordered by mean minus 0.30 SD.", "Rows are randomly permuted."
        )
        blank = (
            shuffled.partition("## AVAILABLE SINGLE EDITS")[0]
            + """## AVAILABLE SINGLE EDITS
ID and replacement, in random order. There are no prior estimates here.
Protect useful prior edits and explore a
different mechanism after a failure. Text and AV shifts add to the global dropout on that branch.
sum, residual, gate, product and balanced use shared-width projections. spread and motion
append temporal statistics. The program computes shapes and renders a complete child.
"""
            + "\n".join(f"{k} {ACTIONS[k][0]}={ACTIONS[k][1]}" for k in order)
            + """
Pick one listed ID. Relate it to a measured failure or an empirical opportunity.
"""
        )
        prompts = {"ordered": prompt, "shuffled": shuffled, "blind": blank}
    else:
        prompts = {"current": prompt, "initial": text(0)}
    return cfg, state, offers, pid, prompts, original


def request(job):
    cfg, prompt, i, target = job
    if target.exists():
        return
    client = ChatClient(cfg["llm"], cfg["search_space"], cfg["seed"])
    client.counter["propose"] = i - 1
    client.chat(SYSTEM, prompt)
    write_json(target, client.last)


def proposal_rows(root, path, workers, verify):
    jobs = []
    contexts = []
    for s in SEEDS:
        for i in POINTS:
            cfg, state, offers, pid, prompts, orig = cases(root, s, i)
            reference = decode(state, offers, clean_response(orig["response"])).metadata.get("op")
            for key, prompt in prompts.items():
                target = path / "requests" / f"s{s}_{i:02d}_{key}.json"
                jobs.append((cfg, prompt, i, target))
                contexts.append(
                    (s, i, key, pid, prompt, orig["seed"], state, offers, target, reference)
                )
    if not verify:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(request, jobs))
    rows = []
    recipes = {}
    for s, i, key, pid, prompt, request_seed, state, offers, target, ref in contexts:
        msg = read_json(target)
        require(
            msg["kind"] == "propose"
            and msg["system"] == SYSTEM
            and msg["prompt"] == prompt
            and msg["seed"] == request_seed,
            "paired input and proposal RNG",
        )
        child = decode(state, offers, clean_response(msg["response"]))
        row = {
            "search": s,
            "trial": i,
            "parent": pid,
            "condition": key,
            "original": ref,
            "op": child.metadata.get("op"),
            "state_id": child.metadata.get("state_id"),
            "request_hash": sha256_file(target),
            "status": "invalid" if child.parse_error else "generated",
        }
        if not child.parse_error:
            recipes[row["state_id"]] = child.code
        rows.append(row)
    return rows, recipes


def train(job):
    folder, config, code = job
    if (folder / "eval.json").exists():
        return
    write_text(folder / "recipe.py", code)
    run_evaluator(
        folder / "recipe.py", config, folder / "eval.json", seeds=PROBE_SEEDS, timeout=1800
    )


def paired(rows):
    by_id = {(r["search"], r["trial"], r["condition"]): r for r in rows}
    out = {}
    for first, second in COMPARISONS:
        pairs = [
            (x, by_id[(s, i, second)]) for (s, i, version), x in by_id.items() if version == first
        ]
        valid = [(x, y) for x, y in pairs if x["status"] == y["status"] == "ok"]
        delta = [x["score"] - y["score"] for x, y in valid]
        out[first + "-" + second] = {
            "states": len(pairs),
            "valid": len(valid),
            "changed": sum(x["op"] != y["op"] for x, y in valid),
            "wins": sum(d > 0 for d in delta),
            "ties": sum(d == 0 for d in delta),
            "losses": sum(d < 0 for d in delta),
            "mean": sum(delta) / len(delta) if delta else None,
        }
    for k in ("ordered", "current"):
        selected = [r for r in rows if r["condition"] == k and r["original"]]
        out[k + "_matches"] = {
            "valid_originals": len(selected),
            "same_edit": sum(r["op"] == r["original"] for r in selected),
        }
    return out


def study(root, workers=4, verify=True, save=None):
    require(not set(PROBE_SEEDS) & set(TRAIN + FINAL), "probe seeds separate")
    experiment = root / "v3_s0"
    if not verify:
        require(
            not any(f.exists() for f in root.glob("*/selection.json")), "probe before selection"
        )
    path = experiment / "proposal_probe"
    rows, recipes = proposal_rows(root, path, workers, verify)
    config = experiment / "config.yaml"
    cfg = load_config(config)
    source = read_json(experiment / "launch.json")["dataset_sha256"]
    if not verify:
        print(
            f"Collected {len(rows)} additional requests, {len(recipes)} distinct states.",
            flush=True,
        )
        with ProcessPoolExecutor(max_workers=workers) as pool:
            list(pool.map(train, [(path / key, config, code) for key, code in recipes.items()]))
    data = {}
    for key, code in recipes.items():
        folder = path / key
        require((folder / "recipe.py").read_text() == code, "exact probe child")
        ev = read_json(folder / "eval.json")
        row = {"status": ev["status"], "eval_hash": sha256_file(folder / "eval.json")}
        if ev["status"] == "ok":
            check_evaluation(ev, cfg["eval"], PROBE_SEEDS, sha256_file(folder / "recipe.py"))
            require(ev["source_sha256"] == source, "probe data")
            row.update(score=ev["score_mean"], epochs=sum(t["epochs_run"] for t in ev["per_seed"]))
        data[key] = row
    for r in rows:
        if r["state_id"]:
            r.update(data[r["state_id"]])
    report = {
        "requests": len(rows),
        "unique_programs": len(data),
        "seeds": PROBE_SEEDS,
        "epochs": sum(r.get("epochs", 0) for r in data.values()),
        "rows": rows,
        "paired": paired(rows),
    }
    if verify:
        close(read_json(path / "report.json"), report, "archived probe")
    else:
        write_json(path / "report.json", report)
    if save:
        save_table(save / "probe.csv", rows)
        write_json(save / "probe.json", {k: v for k, v in report.items() if k != "rows"})
    return report


if __name__ == "__main__":
    import os

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=BASE)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--out", type=Path)
    args = p.parse_args()
    if not args.verify and not os.environ.get("RSI_API_KEY"):
        os.environ["RSI_API_KEY"] = (ROOT / ".local/llm-key").read_text().strip()
    report = study(args.root, args.workers, args.verify, args.out)
    print(report["paired"])
