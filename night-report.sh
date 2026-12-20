#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
while true; do
    active=$(systemctl --user is-active x2-night-cpu || true)
    if [[ -f .lab/night/morning.md ]]; then
        python3 morning.py >.lab/night/summary.next
        mv .lab/night/summary.next .lab/night/summary.md
    fi
    [[ $active == active || $active == activating ]] || exit 0
    sleep 20
done
