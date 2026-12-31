#!/usr/bin/env bash
# One loopback vLLM process. Run with the serving Python environment active.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${CUDA_VISIBLE_DEVICES:?Set CUDA_VISIBLE_DEVICES to one available H100 index}"
if [[ "$CUDA_VISIBLE_DEVICES" == *,* ]]; then
  echo "Please expose one GPU only" >&2
  exit 2
fi
mkdir -p .local
if [[ ! -s .local/llm-key ]]; then
  (umask 077 && python -c 'import secrets; print(secrets.token_hex(32))' > .local/llm-key)
fi
export VLLM_API_KEY="$(cat .local/llm-key)"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export OMP_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
exec python -B -m vllm.entrypoints.openai.api_server \
  --model "${MODEL:-.local/qwen35}" --served-model-name improver \
  --host 127.0.0.1 --port "${PORT:-18081}" --gpu-memory-utilization "${GPU_MEMORY_FRACTION:-0.40}" \
  --max-model-len 32768 --max-num-seqs "${MAX_SEQUENCES:-1}" --no-enable-prefix-caching \
  --limit-mm-per-prompt '{"image":0,"video":0}' --enforce-eager
