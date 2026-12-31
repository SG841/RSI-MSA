"""Evolution tree and score-based selection. All attempts count as children."""

from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

from .config import append_json, read_json, sha256_file, write_json


def read_lines(path):
    path = Path(path)
    return (
        [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if path.exists()
        else []
    )


def decision(parent, ev, cfg):
    if ev.get("status") != "ok":
        return {
            "status": "invalid",
            "score": None,
            "score_std": None,
            "delta": None,
            "se": None,
            "threshold": None,
        }
    n = len(ev["seeds"])
    delta = ev["score_mean"] - parent["score"]
    se = math.sqrt((ev["score_std"] ** 2 + parent["score_std"] ** 2) / n)
    thr = max(cfg["accept_min_delta"], cfg["accept_k"] * se)
    return {
        "score": ev["score_mean"],
        "score_std": ev["score_std"],
        "delta": delta,
        "se": se,
        "threshold": thr,
        "status": "accepted" if delta > thr else "rejected",
    }


def inventory(folder):
    return {
        p.name: sha256_file(p)
        for p in sorted(folder.iterdir())
        if p.is_file() and p.name != "node.json"
    }


class Archive:
    def __init__(self, run):
        self.run = Path(run)
        self.path = self.run / "archive.jsonl"
        self.nodes = read_lines(self.path)

    def folder(self, i):
        return self.run / f"nodes/{i:04d}"

    def add(self, node):
        i = node["id"]
        if i != len(self.nodes) or (i and self.nodes[node["parent_id"]]["status"] != "accepted"):
            raise ValueError("Invalid archive addition")
        node["artifacts"] = inventory(self.folder(i))
        write_json(self.folder(i) / "node.json", node)
        append_json(self.path, node)
        self.nodes.append(node)

    def verify_node(self, i):
        node = self.nodes[i]
        if (
            node["id"] != i
            or read_json(self.folder(i) / "node.json") != node
            or inventory(self.folder(i)) != node["artifacts"]
        ):
            raise ValueError(f"Corrupt archive node {i}")

    def lineage(self, i):
        result = []
        while i is not None:
            node = self.nodes[i]
            result.append(node)
            if node["parent_id"] is not None and not 0 <= node["parent_id"] < i:
                raise ValueError("Broken lineage")
            i = node["parent_id"]
        return result[::-1]

    def best(self):
        return max((n for n in self.nodes if n["status"] == "accepted"), key=lambda n: n["score"])

    def weights(self, tau):
        pool = [n for n in self.nodes if n["status"] == "accepted"]
        top = max(n["score"] for n in pool)
        children = Counter(n["parent_id"] for n in self.nodes)
        return {n["id"]: math.exp((n["score"] - top) / tau) / (1 + children[n["id"]]) for n in pool}

    def select_parent(self, rng, tau=1.0):
        weights = self.weights(tau)
        i = rng.choices(list(weights.keys()), weights=list(weights.values()), k=1)[0]
        return self.nodes[i]
