#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
while systemctl --user is-active --quiet x2-night-cpu; do sleep 30; done
sleep 30
if grep -q '^Completed both passes' .lab/night/morning.md; then
    python3 cascade-follow.py --verify
else
    printf '\nReference verification deferred because the CPU sweep stopped early.\n' >>.lab/night/cascade.md
fi
python3 morning.py >.lab/night/summary.after
mv .lab/night/summary.after .lab/night/summary.md
