#!/usr/bin/env bash
# Fully offline after package installation. Never uses the MOSI test split.
set -euo pipefail
cd "$(dirname "$0")/.."
python -m unittest discover -v
python -m rsi.data --make-synthetic data/tiny.pkl --small
common=(data.path=data/tiny.pkl data.dataset=synthetic eval.device=cpu 'eval.seeds=[0,1]' eval.max_epochs=8)
python loop.py --overwrite --set exp_name=smoke "${common[@]}" llm.provider=mock loop.iterations=8 meta.every=3
python loop.py --overwrite --set exp_name=smoke_random "${common[@]}" improver.type=random meta.enabled=false loop.iterations=4
python final_test.py --run runs/smoke --lineage --seeds 100 101
python final_test.py --run runs/smoke_random --seeds 100 101
python audit.py runs/smoke runs/smoke_random --with-data
python analysis/analyze.py runs/smoke runs/smoke_random --out runs/_dev_analysis
