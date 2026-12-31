"""Validated experiment inputs and file operations used by the locked evaluator."""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

import yaml

ROOT = Path(__file__).resolve().parents[1]
DEFAULT = ROOT / "configs/default.yaml"


def load_config(path=DEFAULT, overrides=()):
    cfg = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    for arg in overrides or ():
        dotted, eq, raw = arg.partition("=")
        if not eq:
            raise ValueError(f"Override must be key=value: {arg}")
        parts = dotted.split(".")
        target = cfg
        for key in parts[:-1]:
            target = target[key]
        if parts[-1] not in target and not dotted.startswith("llm.extra_body."):
            raise KeyError(f"Unknown setting: {dotted}")
        value = yaml.safe_load(raw)
        # PyYAML treats scientific notation without a decimal point as a string.
        if isinstance(value, str) and re.fullmatch(r"[+-]?\d+[eE][+-]?\d+", raw):
            value = float(value)
        target[parts[-1]] = value
    validate(cfg)
    return cfg


def validate_seeds(seeds):
    if (
        not isinstance(seeds, list)
        or not seeds
        or any(type(seed) is not int or not 0 <= seed < 2**32 for seed in seeds)
        or len(set(seeds)) != len(seeds)
    ):
        raise ValueError("Seeds must be distinct unsigned 32-bit integers")


def validate(cfg):
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", str(cfg["exp_name"])):
        raise ValueError("Invalid experiment name")
    if not isinstance(cfg["exp_name"], str):
        raise ValueError("exp_name must be a string")
    ev, loop, meta, llm = [cfg[key] for key in ("eval", "loop", "meta", "llm")]
    choices = [
        (cfg["improver"]["type"], ("llm", "random")),
        (cfg["improver"]["feedback"], ("full", "score_only")),
        (llm["provider"], ("mock", "openai")),
        (ev["objective"], ("acc2_f1", "neg_mae", "corr")),
    ]
    for value, allowed in choices:
        if value not in allowed:
            raise ValueError(f"Expected one of {allowed}, got {value!r}")
    if not isinstance(ev.get("require_isolation", False), bool):
        raise ValueError("eval.require_isolation must be a boolean")
    validate_seeds(ev["seeds"])
    validate_seeds([cfg["seed"]])
    if not isinstance(meta["enabled"], bool) or not isinstance(llm.get("extra_body", {}), dict):
        raise ValueError("Invalid meta.enabled or llm.extra_body")
    for key, value in [
        ("iterations", loop["iterations"]),
        ("max_repairs", loop["max_repairs"]),
        ("history_len", loop["history_len"]),
        ("every", meta["every"]),
        ("max_epochs", ev["max_epochs"]),
        ("max_params", ev["max_params"]),
        ("threads", ev.get("threads", 1)),
        ("max_tokens", llm["max_tokens"]),
    ]:
        if type(value) is not int or value < (
            0 if key in {"iterations", "max_repairs", "history_len"} else 1
        ):
            raise ValueError(f"Invalid {key}")
    for source, keys, positive in (
        (ev, ("time_limit_per_seed", "timeout"), True),
        (loop, ("accept_k", "accept_min_delta"), False),
        (loop, ("parent_tau",), True),
        (meta, ("min_headroom", "stale_decay"), True),
        (
            meta,
            ("w_accept", "w_norm_delta", "w_invalid", "max_invalid_rate", "max_invalid_jump"),
            False,
        ),
        (llm, ("timeout",), True),
        (llm, ("temperature",), False),
    ):
        for key in keys:
            value = source[key]
            if not math.isfinite(value) or value < 0 or (positive and value == 0):
                raise ValueError(f"Invalid {key}")
    if (
        not math.isfinite(meta["score_cap"])
        or max(meta[key] for key in ("stale_decay", "max_invalid_rate", "max_invalid_jump")) > 1
    ):
        raise ValueError("Invalid meta thresholds")
    if not all(isinstance(v, list) and v for v in cfg["search_space"].values()):
        raise ValueError("Empty search space")


def sha256_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write_text(path, text):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf-8") as f:
        f.write(text)
    os.replace(f.name, path)


def write_json(path, obj):
    write_text(path, json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def append_json(path, obj):
    with Path(path).open("a", encoding="utf-8") as f:
        f.write(json.dumps(obj, ensure_ascii=False, allow_nan=False) + "\n")
