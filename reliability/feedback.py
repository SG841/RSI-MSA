"""Make the actual edit and measured behavior visible to both generator roles."""

from __future__ import annotations

import ast
from collections import Counter

import numpy as np

from rsi.prompts import show
from rsi.recipe_utils import get_config

from .gate import predictions


def code_changes(parent_code, child_code):
    """Do not confuse a generated description with the changes to executed code."""

    def definitions(code):
        return {
            t.name: ast.dump(t)
            for t in ast.parse(code).body
            if isinstance(t, (ast.FunctionDef, ast.ClassDef))
        }

    pa, ch = get_config(parent_code), get_config(child_code)
    old, new = definitions(parent_code), definitions(child_code)
    return {
        "config": {
            str(k): [pa.get(k), ch.get(k)]
            for k in sorted(pa.keys() | ch.keys(), key=str)
            if (k in pa) != (k in ch) or pa.get(k) != ch.get(k)
        },
        "definitions": [k for k in sorted(old.keys() | new.keys()) if old.get(k) != new.get(k)],
    }


def edit(node):
    if node["status"] == "invalid":
        return node["change_summary"][:95]
    changed = node["changes"]
    description = [f"{k}={v[1]}" for k, v in changed["config"].items()]
    description += changed["definitions"]
    return (", ".join(description) or "no config or definition change")[:115]


def receipt(node):
    info = node.get("feedback")
    if not info:
        return f"invalid {node['error_type']}: {edit(node)}"
    weak = info["weak"]
    reason = ",".join(info["blocked"]) or "pass"
    if info["duplicate_of"] is not None:
        reason += f" of #{info['duplicate_of']}"
    return (
        f"Actual dS={node['delta']:+.3f}, confirm={info['confirm_gain']:+.3f}, "
        f"weak fix/break={weak['fixed']}/{weak['broken']}, "
        f"dMAE={info['mae_change']:+.3f}, decision={reason}. Edit: {edit(node)}"
    )


def policy_nodes(nodes):
    """Only this view has the penalized delta. The durable node always keeps the raw dS."""
    return [
        n | {"change_summary": receipt(n), "delta": n.get("feedback", {}).get("policy_signal")}
        for n in nodes
    ]


def proposal_strategy(strategy, parent, ev, past, cfg):
    y, p = np.asarray(ev["valid_labels"]), predictions(ev)
    weak = (y != 0) & (np.abs(y) < 1)
    err = (p > 0) != (y[None, :] > 0)
    profile = {
        "weak_nonzero_per_seed": int(weak.sum()),
        "positive_missed": int(err[:, weak & (y > 0)].sum()),
        "negative_missed": int(err[:, weak & (y < 0)].sum()),
        "weak_unanimous_errors": int(err[:, weak].all(axis=0).sum()),
        "weak_seed_disagreement": int(((p.min(axis=0) <= 0) & (p.max(axis=0) > 0) & weak).sum()),
    }
    local = [n for n in past if n["parent_id"] == parent["id"]]
    attempts = []
    for n in local[-8:]:
        line = f"#{n['id']} {receipt(n)}"
        if info := n.get("feedback"):
            line += (
                f" seed wins={info['seed_wins']}, video wins={info['positive_deletions']}"
                f"/{len(info['delete_video_gains'])}, all net={info['all']['net']:+d}"
            )
        attempts.append(line)
    failures = Counter(r for n in local for r in n.get("feedback", {}).get("blocked", []))
    categories = Counter(n["category"] for n in local)
    rule = cfg["reliability"]
    return f"""{strategy.strip()}

## MEASURED PARENT STATE AND DECISION FEEDBACK
The exact parent code below is authoritative. Rejected attempts are NOT inherited.
Only edit one mechanism. Keep CONFIG, widths, optimizer, dropout order and budgets unchanged
except where required by the edit. No speculative refactoring. Avoid repeating an identical
configuration or a loss with identical gradients. Show which measured failure this edit targets.
Weak = 0 < |label| < 1. Counts across {len(p)} training seeds: {show(profile)}
Parent #{parent["id"]} actual CONFIG: {show(ev["recipe_config"])}
For this parent, categories tried: {show(dict(categories))}; failed checks: {show(dict(failures))}
Observed effects on the same parent, not author claims:
{chr(10).join(attempts) or "(first attempt on this parent)"}

Acceptance requires a novel prediction vector, pooled gain above the paired uncertainty
threshold (floor {cfg["loop"]["accept_min_delta"]}), positive mean gain after the first
{rule["pilot_size"]} seeds, no net loss on weak polarity, dMAE <= {rule["max_mae_increase"]}
and positive gain after at least {100 * rule["min_video_fraction"]:.0f}% of video deletions.
Use this evidence to select an untried edit. If a family repeatedly fails or duplicates outputs,
try another family (feature pooling, fusion, regularization, capacity, optimization or loss).
Protect near-zero decisions and reliable text. Keep gradients continuous in any auxiliary loss.
BCE targets must be 0 or 1; never take sign of logits before a loss. Schedulers step per batch.
Verify layer input widths against actual projected outputs. Return a runnable child, not a no-op.
"""
