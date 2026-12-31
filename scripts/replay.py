"""Execute Level 1 and Level 2 offline against recorded replies, retraining every trial."""

import argparse
import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit import audit, close, require
from loop import search
from rsi.archive import Archive, read_lines
from rsi.config import ROOT, load_config, read_json, sha256_file, write_json
from rsi.llm_client import clean_response


def transcript(source, limit):
    updates = {
        m["last"] + 1: m["next_version"]
        for m in read_lines(source / "strategies/strategy_log.jsonl")
        if m["event"] == "update"
    }
    for i in range(1, limit + 1):
        if i in updates:
            yield read_json(source / f"strategies/v{updates[i]}_meta_exchange.json")
        yield from read_json(source / f"nodes/{i:04d}/exchanges.json")


def normalize_paths(s):
    # File paths in a traceback may differ between checkouts.
    return re.sub(r'File "[^"\n]+/(rsi/|site-packages/)', r'File "\1', s)


class RecordedClient:
    def __init__(self, source, n):
        self.replies = transcript(source, n)
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0, "seconds": 0.0}

    def chat(self, system, prompt):
        item = next(self.replies, None)
        require(item and system == item["system"], "unexpected role or extra request")
        same = prompt == item["prompt"]
        if not same and item["kind"] == "repair":
            same = normalize_paths(prompt) == normalize_paths(item["prompt"])
        require(
            same, f"feedback diverged at message {self.usage['calls'] + 1}. Refusing to replay."
        )
        self.last = item | {"prompt": prompt, "seconds": 0.0, "recorded": True}
        self.usage["calls"] += 1
        for key in ("prompt_tokens", "completion_tokens"):
            self.usage[key] += item[key]
        return clean_response(item["response"])


def replay(source, out, through=None):
    if out.exists():
        raise FileExistsError(f"Use a fresh replay directory: {out}")
    audit(source, include_final=False)
    cfg = load_config(source / "config.yaml")
    count = cfg["loop"]["iterations"]
    limit = count if through is None else through
    if not 0 <= limit <= count:
        raise ValueError("Requested iteration is outside recorded search")
    cfg["loop"]["iterations"] = limit
    cfg["exp_name"] = out.name
    cfg["replay_of"] = sha256_file(source / "summary.json")
    client = RecordedClient(source, limit)
    if "proposal_study" in cfg:
        from proposals.driver import search as run_search
    elif "reliability" in cfg:
        from reliability.search import search as robust_search

        run_search = robust_search
    else:
        run_search = search
    run_search(cfg, out, client_factory=lambda *_: client)
    if cfg["improver"]["type"] == "llm":
        require(next(client.replies, None) is None, "unused replies")
    report = compare_replay(source, out)
    write_json(out / "replay_check.json", report)
    print("Reproduced search from recorded replies. No API or test features used.")
    print(report)


def compare_replay(source, out):
    """Compare the trace itself as well as the final score, including failed attempts."""
    expected, actual = Archive(source), Archive(out)
    digest = sha256_file(source / "summary.json")
    require(load_config(out / "config.yaml").get("replay_of") == digest, "replay source")
    checked = audit(out)
    result = {
        "source": source.name,
        "source_summary": digest,
        "proposals": len(actual.nodes) - 1,
        "messages": checked["messages"],
        "policies": checked["versions"],
        "lineage": read_json(out / "summary.json")["best_lineage"],
        "validated_predictions": 0,
        "max_abs_prediction_delta": 0.0,
        "failed_nodes": [],
        "matched_repair_prompts_after_path_normalization": 0,
    }
    for v in range(checked["versions"]):
        rel = f"strategies/v{v}.md"
        require(sha256_file(source / rel) == sha256_file(out / rel), f"strategy v{v}")
    if checked["messages"]:
        limit = len(actual.nodes) - 1
        for x, y in zip(transcript(source, limit), transcript(out, limit), strict=True):
            require(x["system"] == y["system"] and x["response"] == y["response"], "reply mismatch")
            if x["prompt"] != y["prompt"]:
                require(
                    x["kind"] == "repair"
                    and normalize_paths(x["prompt"]) == normalize_paths(y["prompt"]),
                    "unexpected prompt mismatch",
                )
                result["matched_repair_prompts_after_path_normalization"] += 1
    for i, node in enumerate(actual.nodes):
        for key in ("status", "parent_id", "score", "delta", "strategy_version", "n_repairs"):
            close(expected.nodes[i][key], node[key], f"#{i} {key}", 1e-7)
        if "feedback" in expected.nodes[i]:
            close(expected.nodes[i]["feedback"], node["feedback"], f"#{i} feedback", 1e-7)
        require(
            expected.nodes[i]["artifacts"]["recipe.py"] == node["artifacts"]["recipe.py"],
            f"#{i} proposed source",
        )
        require(expected.nodes[i]["attempt_errors"] == node["attempt_errors"], f"#{i} error types")
        if node["status"] == "invalid":
            result["failed_nodes"].append(i)
            continue
        original = read_json(expected.folder(i) / "eval.json")
        new = read_json(actual.folder(i) / "eval.json")
        for left, right in zip(original["per_seed"], new["per_seed"], strict=True):
            require(left["seed"] == right["seed"], "training seed order")
            for x, y in zip(left["valid_pred"], right["valid_pred"], strict=True):
                result["max_abs_prediction_delta"] = max(
                    result["max_abs_prediction_delta"], abs(x - y)
                )
                result["validated_predictions"] += 1
    require(result["max_abs_prediction_delta"] <= 1e-6, "retrained prediction divergence")
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--through", type=int)
    a = p.parse_args()
    src, dst = a.source.resolve(), a.out.resolve()
    os.chdir(ROOT)
    replay(src, dst, a.through)
