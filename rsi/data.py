"""One-time import of trusted MMSA features and split-specific, pickle-free loading."""

from __future__ import annotations

import argparse
import pickle
import re
from pathlib import Path

import numpy as np

from .config import read_json, sha256_file, write_json

SPLITS = ("train", "valid", "test")
MODALITIES = ("text", "audio", "vision")
SOURCE_SHA256 = "d3994fd25681f9c7ad6e9c6596a6fe9b4beb85ff7d478ba978b124139002e5f9"


def split_dir(path):
    path = Path(path)
    return path if path.is_dir() else path.with_name(path.name + ".splits")


def _finite(values):
    return np.nan_to_num(np.asarray(values, dtype=np.float32), nan=0.0, posinf=0.0, neginf=0.0)


def _extract(raw):
    values = {key: _finite(raw[key]) for key in MODALITIES}
    n, length, _ = values["text"].shape
    if (
        not n
        or not length
        or any(x.ndim != 3 or x.shape[:2] != (n, length) for x in values.values())
    ):
        raise ValueError("Inconsistent modality shapes")
    if "text_bert" in raw:
        mask = _finite(raw["text_bert"][:, 1, :]) > 0
    else:
        mask = np.abs(values["text"]).sum(-1) > 0
    if mask.shape != (n, length):
        raise ValueError("Invalid token mask")
    mask[:, 0] = True
    values["mask"] = mask.astype(np.float32)
    values["label"] = _finite(raw["regression_labels"]).reshape(n)
    values["raw_text"] = np.asarray(raw.get("raw_text", [""] * n), dtype=str).reshape(n)
    ids = np.asarray(raw.get("id", np.arange(n)), dtype=str).reshape(n)
    # Support both video$_$segment and video[segment]. Keep anonymous group indices only.
    _, groups = np.unique(
        [re.sub(r"\[\d+\]$", "", ident.partition("$_$")[0]) for ident in ids], return_inverse=True
    )
    values["group"] = groups.astype(np.int64)
    return values


def prepare(path, *, expected_sha=None, kind="custom"):
    """Offline conversion only. Never called by search, even if a split is missing."""
    source = Path(path)
    fingerprint = sha256_file(source)
    if expected_sha is not None and fingerprint != expected_sha:
        raise ValueError("Source SHA-256 mismatch")
    # Pickle can execute code. Only prepare files from a trusted, verified source.
    with source.open("rb") as f:
        raw = pickle.load(f)
    out = split_dir(source)
    out.mkdir(parents=True, exist_ok=True)
    info = {"format": 1, "source_sha256": fingerprint, "kind": kind, "splits": {}}
    for split in SPLITS:
        arrays = _extract(raw[split])
        target = out / (split + ".npz")
        np.savez(target, **arrays)
        info["splits"][split] = {
            "sha256": sha256_file(target),
            "shapes": {name: list(v.shape) for name, v in arrays.items()},
            "groups": int(arrays["group"].max()) + 1,
        }
    write_json(out / "manifest.json", info)
    return info


def manifest(path):
    info_path = split_dir(path) / "manifest.json"
    if not info_path.is_file():
        raise FileNotFoundError(
            f"Missing {info_path}. Run scripts/download_data.py or python -m rsi.data --prepare <trusted.pkl> first."
        )
    return read_json(info_path)


def _normalize(data):
    train = data["train"]
    for key in ("audio", "vision"):
        tokens = train[key][train["mask"] > 0].astype(np.float64)
        mu = tokens.mean(0)
        sd = np.sqrt(tokens.var(0)) + 1e-6
        for split in data.values():
            split[key] = np.clip((split[key] - mu) / sd, -10, 10).astype(np.float32)
    return data


def load_splits(path, splits=("train", "valid")):
    """Open only requested split files. Never fall back to unpickling a monolith."""
    if "train" not in splits or not set(splits).issubset(SPLITS):
        raise ValueError("Request train for normalization and known splits only")
    info = manifest(path)
    data = {}
    for split in splits:
        p = split_dir(path) / f"{split}.npz"
        if sha256_file(p) != info["splits"][split]["sha256"]:
            raise ValueError(f"Split checksum mismatch: {split}")
        with np.load(p, allow_pickle=False) as part:
            data[split] = {k: part[k] for k in part.files}
    return _normalize(data)


def feature_dims(data):
    train = data["train"]
    return {key: train[key].shape[-1] for key in MODALITIES} | {"seq_len": train["mask"].shape[1]}


def make_synthetic(path, seed=42, small=False):
    rng = np.random.default_rng(seed)
    sizes = (192, 72, 96) if small else (1284, 229, 686)
    dims = (48, 5, 20) if small else (768, 5, 20)
    length = 12 if small else 50
    axes = [rng.normal(size=d) / np.sqrt(d) for d in dims]
    raw = {}
    for split, n in zip(SPLITS, sizes, strict=True):
        y = rng.uniform(-3, 3, n).astype(np.float32)
        y[::27] = 0
        rev = rng.random(n) < 0.2
        pad = np.arange(length) < rng.integers(4, length + 1, (n, 1))
        bert = np.zeros((n, 3, length), dtype=np.int32)
        bert[:, 1] = pad
        part = {
            "regression_labels": y,
            "text_bert": bert,
            "id": [f"synthetic-{i}[0]" for i in range(n)],
            "raw_text": [f"Synthetic utterance {i}" for i in range(n)],
        }
        for name, axis, scale, noise in zip(
            MODALITIES, axes, (2.0, 0.9, 0.7), (0.3, 1.25, 1.45), strict=True
        ):
            signal = np.where(rev, -y, y) if name == "text" else y
            cue = signal * scale + rng.normal(0, noise, n)
            x = rng.standard_normal((n, length, len(axis)), dtype=np.float32)
            x += cue[:, None, None] * axis[None, None, :]
            part[name] = x * pad[..., None]
        raw[split] = part
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        pickle.dump(raw, f, protocol=4)
    return prepare(path, kind="synthetic")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--make-synthetic")
    group.add_argument("--inspect")
    group.add_argument("--prepare", help="Convert a trusted MMSA pickle once, outside search")
    parser.add_argument("--small", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.make_synthetic:
        info = make_synthetic(args.make_synthetic, args.seed, args.small)
    elif args.prepare:
        info = prepare(args.prepare)
    else:
        info = manifest(args.inspect)
    print(info["kind"], info["source_sha256"])
    for key, split in info["splits"].items():
        print(key, split["shapes"], "groups", split["groups"])


if __name__ == "__main__":
    main()
