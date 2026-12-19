#!/usr/bin/env bash
set -euo pipefail
model=$(realpath "${1:?provide the GGUF path}")
shift
cd "$(dirname "$0")"
ulimit -c 0
mkdir -p .lab/cache
exec systemd-run --user --scope -q -p MemoryMax=12G -p MemorySwapMax=0 taskset -c 6-17 python3 serve.py "$model" "$@"
