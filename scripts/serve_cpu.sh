#!/usr/bin/env bash
# Reproduction profile for a shared host with insufficient free GPU memory.
set -euo pipefail
cd "$(dirname "$0")/.."
MODEL="${MODEL:-.local/Qwen3-Coder-30B-A3B-Instruct-Q8_0.gguf}"
LLAMA_SERVER="${LLAMA_SERVER:-.local/llama-b8121/llama-server}"
mkdir -p .local
if [[ ! -s .local/llm-key ]]; then
  (umask 077 && python -c 'import secrets; print(secrets.token_hex(32))' > .local/llm-key)
fi
exec "$LLAMA_SERVER" --offline -m "$MODEL" --alias improver --host 127.0.0.1 \
  --port "${PORT:-18081}" --api-key-file .local/llm-key --no-webui --no-slots \
  --ctx-size 32768 --parallel 1 --no-context-shift --no-cache-prompt --cache-ram 0 \
  --threads "${THREADS:-24}" --threads-batch "${BATCH_THREADS:-24}" "$@"
