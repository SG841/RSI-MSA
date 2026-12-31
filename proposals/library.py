"""Single-factor edits compiled from immutable source. No raw LM output is evaluated."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from rsi.config import ROOT
from rsi.recipe_utils import get_config

BASELINE = (ROOT / "recipes/baseline.py").read_text(encoding="utf-8")
TEMPLATE = Path(__file__).with_name("template.py").read_text(encoding="utf-8")
INITIAL = get_config(BASELINE) | {
    "fusion": "concat",
    "text_pool": "mean",
    "av_pool": "mean",
    "loss": "l1",
    "act": "relu",
    "schedule": "fixed",
    "text_shift": 0.0,
    "av_shift": 0.0,
    "noise": 0.0,
}
# Factor order fixes the public IDs. The first value of each factor restores the baseline.
FACTORS = {
    "fusion": ("fusion", ["sum", "balanced", "residual", "gate", "flat", "product"]),
    "text_pool": (
        "architecture",
        ["cls", "cls_mix", "inside", "max_mix", "unit", "power", "attention"],
    ),
    "av_pool": ("architecture", ["spread", "motion", "max_mix"]),
    "loss": ("loss", ["huber", "mse_mix", "ordinal", "bce_light", "bce", "bce_weak", "bce_margin"]),
    "dropout": ("regularization", [0.1, 0.3, 0.4, 0.5]),
    "text_shift": ("regularization", [-0.1, 0.1, 0.15, 0.25]),
    "av_shift": ("regularization", [-0.1, 0.1, 0.2]),
    "noise": ("data_augmentation", [0.03, 0.08]),
    "hidden_fusion": ("architecture", [64, 192, 256]),
    "act": ("architecture", ["gelu", "silu"]),
    "lr": ("optimization", [0.0003, 0.0006, 0.0015, 0.002]),
    "weight_decay": ("optimization", [0.0, 0.01, 0.05]),
    "batch_size": ("optimization", [16, 64]),
    "schedule": ("optimization", ["cosine"]),
}
ACTIONS = {
    f"E{j:02d}": (key, value)
    for j, (key, value) in enumerate(
        ((field, x) for field, (_, vals) in FACTORS.items() for x in [INITIAL[field], *vals]), 1
    )
}
PILOT_ACTIONS = [a for a, (k, v) in ACTIONS.items() if INITIAL[k] != v]


def settings(code):
    if code == BASELINE:
        return INITIAL.copy()
    cfg = get_config(code)
    if code != compile_recipe(cfg):
        raise ValueError("Parent does not match the compiled configuration")
    return cfg


def compile_recipe(cfg):
    if cfg.keys() != INITIAL.keys():
        raise ValueError("Unexpected recipe schema")
    for k, v in cfg.items():
        allowed = [INITIAL[k], *FACTORS.get(k, (None, []))[1]]
        if not any(type(v) is type(x) and v == x for x in allowed):
            raise ValueError(f"Unsupported setting {k}")
    # Returning to the unmodified baseline restores the exact bytes of node zero.
    if cfg == INITIAL:
        return BASELINE
    body = "CONFIG = {\n" + "".join(f"    {k!r}: {cfg[k]!r},\n" for k in INITIAL) + "}"
    if TEMPLATE.count("CONFIG = {}") != 1:
        raise ValueError("Bad recipe template")
    return TEMPLATE.replace("CONFIG = {}", body)


def signature(cfg):
    text = json.dumps(cfg, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


def change(cfg, op):
    key, value = ACTIONS[op]
    if cfg[key] == value:
        raise ValueError("Inactive edit")
    return cfg | {key: value}


def menu(parent, past):
    seen = {signature(INITIAL)}
    seen.update(r["state_id"] for r in past if r.get("state_id"))
    candidates = []
    for op, (key, value) in ACTIONS.items():
        if parent[key] != value and signature(change(parent, op)) not in seen:
            candidates.append(op)
    return candidates
