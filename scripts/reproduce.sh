#!/usr/bin/env bash
# From-scratch searches. Use a fresh checkout or resume the same experiment.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -f .local/llm-key ]]; then export RSI_API_KEY="$(cat .local/llm-key)"; fi

bash scripts/run_study.sh --phase search
python -m scripts.followup --phase search
bash scripts/run_study.sh --phase probe
python -m analysis.seed_sensitivity runs/{full,score_only,no_meta,random}
# The archived loss and gradient checks concern specific generated code and
# are repeated on the original records only.
if [[ -f analysis/output/holdout_plan.json ]]; then
  python -m scripts.seal_study --verify
else
  python -m scripts.seal_study
fi
bash scripts/run_study.sh --phase test
python -m scripts.followup --phase test
bash scripts/run_study.sh --phase analyze
python -m analysis.initial_policy
python -m analysis.contrasts --policy runs/full{,_s1,_s2} \
  --sensitivity runs/{full,score_only,no_meta,random}
python -m analysis.diagnose runs/{full,score_only,no_meta,random,guided}{,_s1,_s2}
