#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
ulimit -f 65536
test "$(df -B1 --output=avail .|tail -1)" -gt $((20*1024**3+384*1024**2))
exec python3 "$H/scripts/guard.py" --stop-c 68 --growth-gib 0 --seconds 110 -- "$@"
