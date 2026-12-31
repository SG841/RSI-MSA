"""Download a pinned MMSA pickle, verify it before conversion, then split it offline."""

import argparse
import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rsi.config import ROOT, sha256_file
from rsi.data import SOURCE_SHA256, prepare

REPO = "tamb2203579/CMU-MOSI"
REVISION = "092c41f8843df675ab8a169e41419e74e6ae05da"
FILE = "Processed/aligned_50.pkl"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "data/MOSI/aligned_50.pkl")
    parser.add_argument("--endpoint", default=os.getenv("HF_ENDPOINT"))
    args = parser.parse_args()
    dest = args.out
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.is_file():
        from huggingface_hub import hf_hub_download

        cached = hf_hub_download(
            REPO, FILE, repo_type="dataset", revision=REVISION, endpoint=args.endpoint
        )
        if sha256_file(cached) != SOURCE_SHA256:
            raise ValueError("Unexpected MOSI file")
        shutil.copyfile(cached, dest)
    info = prepare(dest, expected_sha=SOURCE_SHA256, kind="CMU-MOSI")
    print(dest, info["source_sha256"])
    for name, split in info["splits"].items():
        print(name, split["shapes"], "video groups", split["groups"])


if __name__ == "__main__":
    main()
