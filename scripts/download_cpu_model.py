"""Optional CPU profile. Fetch one pinned Q8_0 model, never executable model code."""

import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from rsi.config import ROOT, sha256_file

REPO = "unsloth/Qwen3-Coder-30B-A3B-Instruct-GGUF"
REVISION = "b17cb02dd882d5b6ab62fc777ad2995f19668350"
NAME = "Qwen3-Coder-30B-A3B-Instruct-Q8_0.gguf"
DIGEST = "4ff1cff607804037bf6d2168249c570baa4e1621292b159c0e06591e0d7c3066"


def main():
    local = ROOT / ".local"
    model = local / NAME
    if not model.is_file():
        hf_hub_download(REPO, NAME, revision=REVISION, local_dir=local)
    if sha256_file(model) != DIGEST:
        raise ValueError("GGUF digest mismatch")
    print(model, DIGEST)


if __name__ == "__main__":
    main()
