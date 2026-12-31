"""Validation-only paired decisions and diagnostics for the second experiment."""

from __future__ import annotations

import hashlib
import math

import numpy as np

from analysis.paired import confusion_counts, scores_from_counts

RULE = {
    "pilot_size": 3,
    "max_mae_increase": 0.05,
    "min_video_fraction": 0.8,
    "min_weak_net": 0,
    "duplicate_penalty": 1.0,
    "guard_penalty": 0.30,
}


def predictions(ev):
    if ev["loaded_splits"] != ["train", "valid"] or ev["objective"] != "acc2_f1":
        raise ValueError("Expected training and validation only, with the polarity objective")
    if [x["seed"] for x in ev["per_seed"]] != ev["seeds"]:
        raise ValueError("Unexpected training seeds")
    p = np.array([x["valid_pred"] for x in ev["per_seed"]], dtype="<f8")
    if p.shape != (len(ev["seeds"]), len(ev["valid_labels"])) or not np.isfinite(p).all():
        raise ValueError("Missing, misaligned or nonfinite predictions")
    return p


def fingerprint(ev):
    """Exact equality over all per-seed validation outputs, including neutral labels."""
    p = predictions(ev)
    p[p == 0] = 0.0  # +0 and -0 are the same prediction.
    return hashlib.sha256(p.tobytes()).hexdigest()


def flips(y, before, after, mask):
    target = y[mask] > 0
    a = (before[:, mask] > 0) == target
    b = (after[:, mask] > 0) == target
    fixed = int(np.count_nonzero(~a & b))
    broken = int(np.count_nonzero(a & ~b))
    return {
        "cases": int(mask.sum()),
        "fixed": fixed,
        "broken": broken,
        "net": fixed - broken,
        "positive_net": int(b[:, target].sum() - a[:, target].sum()),
        "negative_net": int(b[:, ~target].sum() - a[:, ~target].sum()),
    }


def paired_decision(parent, candidate, history, loop, rule):
    """history maps each earlier prediction fingerprint to its first proposal ID."""
    for k in ("seeds", "valid_groups", "valid_labels", "source_sha256"):
        if parent[k] != candidate[k]:
            raise ValueError(f"Cannot pair different {k}")
    start = rule["pilot_size"]
    n = len(parent["seeds"])
    if not 0 < start < n or len(set(parent["seeds"])) != n:
        raise ValueError("Need distinct pilot and confirmation seeds")
    left, right = predictions(parent), predictions(candidate)
    y = np.asarray(parent["valid_labels"])
    weak = (y != 0) & (np.abs(y) < 1)
    if not weak.any():
        raise ValueError("No nonzero weak labels to check")
    diff = np.subtract(candidate["scores"], parent["scores"])
    gain = float(diff.mean())
    se = float(diff.std(ddof=1) / math.sqrt(n))
    threshold = max(loop["accept_min_delta"], loop["accept_k"] * se)
    confirm = float(diff[start:].mean())
    mae = candidate["valid_mean"]["mae"] - parent["valid_mean"]["mae"]
    weak_changes = flips(y, left, right, weak)

    def delete_one(values):
        counts = confusion_counts(y, values, parent["valid_groups"])
        return scores_from_counts(counts.sum(axis=0, keepdims=True) - counts).mean(axis=1)

    leave_out = delete_one(right) - delete_one(left)
    stable = int((leave_out > 0).sum())
    digest = fingerprint(candidate)
    duplicate = history.get(digest)
    checks = {
        "duplicate": duplicate is not None,
        "gain": gain <= threshold,
        "confirmation": confirm <= 0.0,
        "weak": weak_changes["net"] < rule["min_weak_net"],
        "mae": mae > rule["max_mae_increase"],
        "video": stable < math.ceil(rule["min_video_fraction"] * len(leave_out)),
    }
    blocked = [reason for reason, failed in checks.items() if failed]
    signal = gain
    if duplicate is not None:
        signal = min(signal, -rule["duplicate_penalty"])
    if set(blocked) - {"duplicate", "gain"}:
        signal = min(signal, -rule["guard_penalty"])
    return {
        "status": "rejected" if blocked else "accepted",
        "se": se,
        "threshold": threshold,
        "delta": gain,
        "prediction_sha256": digest,
        "feedback": {
            "blocked": blocked,
            "duplicate_of": duplicate,
            "paired_deltas": diff.tolist(),
            "pilot_gain": float(diff[:start].mean()),
            "confirm_gain": confirm,
            "seed_wins": int((diff > 0).sum()),
            "all": flips(y, left, right, y != 0),
            "weak": weak_changes,
            "mae_change": mae,
            "positive_deletions": stable,
            "delete_video_gains": leave_out.tolist(),
            "policy_signal": signal,
        },
    }
