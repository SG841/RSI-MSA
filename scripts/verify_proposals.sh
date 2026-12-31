#!/usr/bin/env bash
# Rebuild all results without a model service, PyTorch or the original features.
set -euo pipefail
cd "$(dirname "$0")/.."
root="${1:-runs/_verified_proposals}"
out="${2:-analysis/output/proposals}"
workers="${WORKERS:-4}"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python -m proposals.archives restore --root "$root" --workers "$workers"
python -m proposals.results --root "$root" --out "$out" --workers "$workers"
python -m proposals.evidence --root "$root" --out "$out"
python -m scripts.check_proposal_scores --root "$root" --out "$out"
python -m proposals.influence --root "$root" --out "$out"
python -m proposals.browser --root "$root" --out "$out"
python -m proposals.figures --out "$out"
echo "Rebuilt $out/summary.md and $out/explorer.html from the sealed records."
