"""Windowed feedback on the proposal policy, with age-aware rollback."""

from __future__ import annotations

from collections import Counter
from statistics import mean

from .config import append_json, write_json, write_text
from .llm_client import exchange_markdown
from .prompts import SYSTEM_META, build_meta_prompt, parse_strategy


def normalized_gain(delta, parent_score, cfg):
    headroom = max(cfg["score_cap"] - parent_score, cfg["min_headroom"])
    return 10.0 * min(3.0, max(-2.0, delta)) / headroom


def window_stats(nodes, cfg):
    if not nodes:
        raise ValueError("Cannot score an empty window")
    gains = [
        normalized_gain(n["delta"], n["parent_score"], cfg)
        for n in nodes
        if n["status"] != "invalid"
    ]
    counts = Counter(n["status"] for n in nodes)
    accept = counts["accepted"] / len(nodes)
    invalid = counts["invalid"] / len(nodes)
    gain = mean(gains) if gains else -1.0
    score = cfg["w_accept"] * accept + cfg["w_norm_delta"] * gain - cfg["w_invalid"] * invalid
    return {
        "accept_rate": accept,
        "invalid_rate": invalid,
        "mean_norm_delta": gain,
        "raw_efficiency": score,
    }


def decayed_score(record, now, cfg):
    score = record["raw_efficiency"]
    age = now - record["window_idx"]
    if age < 0:
        raise ValueError("Negative window age")
    return score * cfg["stale_decay"] ** age if score > 0 else score


def assess(history, version, base_version, window, cfg):
    """Pure transition. The current entry joins the candidate set only if eligible."""
    now = len(history)
    cur = dict(
        version=version, base_version=base_version, window_idx=now, **window_stats(window, cfg)
    )
    reasons = []
    if cur["invalid_rate"] > cfg["max_invalid_rate"]:
        reasons.append("high invalid rate")
    if base_version is not None:
        base = next(r for r in history if r["version"] == base_version)
        if cur["invalid_rate"] - base["invalid_rate"] >= cfg["max_invalid_jump"]:
            reasons.append("invalid rate jump from base")
    cur["hard_reverted"] = bool(reasons)
    table = [r | {"decayed_score": decayed_score(r, now, cfg)} for r in [*history, cur]]
    pool = table[:-1] if reasons and history else table
    eligible = [r for r in pool if not r["hard_reverted"]] or pool
    best = max(eligible, key=lambda row: (row["decayed_score"], row["version"]))
    incumbent = best["version"]
    for r in table:
        r["incumbent"] = r["version"] == incumbent
    reverted = version != incumbent
    if reasons:
        reason = "Hard guard: " + ", ".join(reasons)
        if not history:
            reason += " (first window has no alternative)"
    elif reverted:
        reason = f"v{version} below decayed incumbent v{incumbent}"
    else:
        reason = f"retain v{version}"
    return cur, table, incumbent, reverted, reason


class StrategyManager:
    def __init__(self, cfg, client, initial, folder, mode="full"):
        self.cfg, self.client, self.folder, self.mode = cfg, client, folder, mode
        folder.mkdir(parents=True, exist_ok=True)
        self.docs = [initial.strip() + "\n"]
        self.history = []
        self.base = None
        if not (folder / "v0.md").exists():
            write_text(folder / "v0.md", self.docs[0])

    @property
    def version(self):
        return len(self.docs) - 1

    @property
    def text(self):
        return self.docs[-1]

    def restore(self, records):
        for r in records:
            if r["version"] != self.version or r["window_idx"] != len(self.history):
                raise ValueError("Strategy log is not contiguous")
            self.history.append(r["stats"])
            if r["event"] == "update":
                self.base = r["incumbent"]
                self.docs.append(
                    (self.folder / f"v{r['next_version']}.md").read_text(encoding="utf-8")
                )

    def maybe_update(self, it, nodes):
        if it != len(nodes) + 1:
            raise ValueError("Pass only completed proposal attempts")
        every = self.cfg["every"]
        if (
            not self.cfg["enabled"]
            or not nodes
            or len(nodes) % every
            or len(nodes) // every <= len(self.history)
        ):
            return None
        return self._finish(nodes, rewrite=True)

    def finalize(self, nodes):
        """Evaluate the last completed window without manufacturing an unused strategy."""
        if not self.cfg["enabled"]:
            return
        every = self.cfg["every"]
        if len(nodes) % every:
            tail = nodes[len(self.history) * every :]
            write_json(
                self.folder / "partial_window.json",
                {
                    "version": self.version,
                    "n": len(tail),
                    "first": tail[0]["id"],
                    "last": tail[-1]["id"],
                    **window_stats(tail, self.cfg),
                },
            )
        elif len(nodes) // every > len(self.history):
            self._finish(nodes, rewrite=False)

    def _finish(self, nodes, rewrite):
        window = nodes[-self.cfg["every"] :]
        if any(n.get("strategy_version", self.version) != self.version for n in window):
            raise ValueError("Window crosses strategy versions")
        cur, table, inc, reverted, reason = assess(
            self.history, self.version, self.base, window, self.cfg
        )
        record = {
            **cur,
            "stats": cur,
            "decayed_score": table[-1]["decayed_score"],
            "table": table,
            "first": window[0]["id"],
            "last": window[-1]["id"],
            "incumbent": inc,
            "incumbent_score": table[inc]["decayed_score"],
            "reverted": reverted,
            "reason": reason,
            "event": "update" if rewrite else "close",
            "next_version": None,
            "parse_ok": None,
            "category_status": dict(Counter(f"{n['category']}/{n['status']}" for n in window)),
            "n_repairs": sum(n["n_repairs"] for n in window),
        }
        if rewrite:
            prompt = build_meta_prompt(
                {"version": inc, "text": self.docs[inc]}, table, reason, window, nodes, self.mode
            )
            reply = self.client.chat(SYSTEM_META, prompt)
            new = parse_strategy(reply)
            number = self.version + 1
            record.update(next_version=number, parse_ok=new is not None)
            self.docs.append(new or self.docs[inc])
            self.base = inc
            write_text(self.folder / f"v{number}.md", self.text)
            write_text(
                self.folder / f"v{number}_meta_exchange.md", exchange_markdown(self.client.last)
            )
            write_json(self.folder / f"v{number}_meta_exchange.json", self.client.last)
        self.history.append(cur)
        append_json(self.folder / "strategy_log.jsonl", record)
        return record
