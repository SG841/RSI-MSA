#!/usr/bin/env bash
# Use the local server launched by serve_cpu.sh, including during resume.
set -euo pipefail
cd "$(dirname "$0")/.."
export RSI_API_KEY="$(cat .local/llm-key)"
exec python -m scripts.study --cpu-profile "$@"
