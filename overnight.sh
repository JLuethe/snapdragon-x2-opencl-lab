#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
model=$(realpath "${1:?provide the 1B Q4_0 model}")
exec systemd-run --user --unit=x2-night-cpu --collect --working-directory="$PWD" \
    -p MemoryMax=8G -p MemorySwapMax=0 -p CPUQuota=450% -p CPUQuotaPeriodSec=10ms -p Nice=10 -p RuntimeMaxSec=5h \
    /usr/bin/python3 "$PWD/overnight.py" "$model"
