#!/usr/bin/env bash
# Data-free verification and replotting using only the Git records.
set -euo pipefail
cd "$(dirname "$0")/.."
root="${1:-runs/_verified}"
out="${2:-analysis/output/verified}"
python -m scripts.evidence restore evidence/study.tar.xz --into "$root"
python -m scripts.seal_study --verify --root "$root" --out evidence/holdout_plan.json
all=()
ordered=("$root"/{full,score_only,no_meta,random,guided}{,_s1,_s2})
for s in 0 1 2; do
  suffix="_s$s"
  if [[ "$s" == 0 ]]; then suffix=""; fi
  arms=()
  for arm in full score_only no_meta random; do arms+=("$root/$arm$suffix"); done
  all+=("${arms[@]}")
  python -m analysis.analyze "${arms[@]}" --out "$out/seed$s"
done
python -m analysis.cohort "${all[@]}" --out "$out"
python -m analysis.initial_policy --root "$root" --out "$out/initial_policy"
python -m analysis.contrasts --policy "$root"/full{,_s1,_s2} \
  --sensitivity "$root"/{full,score_only,no_meta,random} --out "$out"
python -m analysis.diagnose "${ordered[@]}" --loss-case "$root/full" --out "$out"
python -m analysis.explorer "${ordered[@]}" --out "$out/explorer.html"
python -m analysis.policy_ranking "$root"/{full,score_only}{,_s1,_s2} --out "$out"
python -m analysis.components "$root/full_s2" --verify --plot "$out/fig_components.png"
cp "$root/_components/full_s2/results.json" "$out/components.json"
cp "$root/_noise_probe/score_only_s1/results.json" "$out/noise_case.json"
echo "Verified and rebuilt reports in $out"
