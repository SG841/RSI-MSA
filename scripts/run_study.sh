#!/usr/bin/env bash
# Reproduce the three matched search repetitions and optional probes.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ -f .local/llm-key ]]; then
  export RSI_API_KEY="$(cat .local/llm-key)"
fi
exec python -m scripts.study --search-seeds 0 1 2 --probes "$@" --set \
  eval.device=cpu eval.require_isolation=true \
  "llm.base_url=http://127.0.0.1:${PORT:-18081}/v1" \
  llm.model_revision=Qwen/Qwen3.5-9B@c202236235762e1c871ad0ccb60c8ee5ba337b9a \
  'llm.extra_body={chat_template_kwargs: {enable_thinking: false}, top_p: 0.8, top_k: 20, min_p: 0.0, presence_penalty: 1.5, repetition_penalty: 1.0}'
