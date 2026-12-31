#!/usr/bin/env bash
# Data-free audit plus artifact reconstruction from saved messages and predictions.
set -euo pipefail
cd "$(dirname "$0")/.."
root="${1:-runs/_reliability_verified}"
out="${2:-analysis/output/reliability}"
python -m scripts.evidence restore evidence/reliability.tar.xz --into "$root"
python -m reliability.continuity --root "$root" --verify
python -m reliability.analyze --root "$root" --out "$out"
python -m reliability.extension analyze --root "$root" --out "$out"
OPENBLAS_NUM_THREADS=1 python scripts/check_reliability_scores.py --root "$root" --out "$out"
python -m reliability.endpoints --root "$root" --out "$out/endpoints.csv"
python -m reliability.subsets --root "$root" --out "$out/fusion.json"
python -m reliability.figures --root "$root" --out "$out"
python -m reliability.browser --root "$root" --out "$out"
echo "Verified all paired searches. See $out/summary.md and $out/explorer.html."
