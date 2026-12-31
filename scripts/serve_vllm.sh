#!/usr/bin/env bash
set -euo pipefail
MODEL="${MODEL:-Qwen/Qwen3-Coder-30B-A3B-Instruct-FP8}"
# Keep the service local. Install vLLM in a separate serving environment.
exec vllm serve "$MODEL" --served-model-name improver \
  --gpu-memory-utilization 0.6 --max-model-len 32768 \
  --host 127.0.0.1 --port "${PORT:-8000}" "$@"
