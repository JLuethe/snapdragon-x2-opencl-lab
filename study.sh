#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ulimit -c 0
exec systemd-run --user --scope -q -p MemoryMax=16G -p MemorySwapMax=0 timeout 1800 taskset -c 6-17 python3 study.py "$@"
