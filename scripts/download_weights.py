"""Fetch and verify the official serving checkpoint at a fixed revision."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from huggingface_hub import snapshot_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rsi.config import ROOT, sha256_file

REPO = "Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8"
REVISION = "dcaee4d4dfc5ee71ad501f01f530e5652438fde0"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--study", action="store_true", help="Verify the Qwen3.5-9B study checkpoint"
    )
    parser.add_argument("--model-path", type=Path)
    args = parser.parse_args()
    name = "qwen35" if args.study else "fp8"
    repo, revision = (
        ("Qwen/Qwen3.5-9B", "c202236235762e1c871ad0ccb60c8ee5ba337b9a")
        if args.study
        else (REPO, REVISION)
    )
    expected = json.loads((ROOT / "configs" / (name + "-sha256.json")).read_text())
    model = args.model_path or ROOT / ".local" / name
    if any(not (model / f).is_file() for f in expected):
        snapshot_download(
            repo, revision=revision, local_dir=model, allow_patterns=list(expected), max_workers=4
        )
    for name, digest in expected.items():
        if sha256_file(model / name) != digest:
            raise ValueError(f"Checksum failure: {name}")
        print("verified", name, flush=True)
    print(repo, revision)


if __name__ == "__main__":
    main()
