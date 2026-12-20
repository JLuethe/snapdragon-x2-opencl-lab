#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
units=${XDG_CONFIG_HOME:-$HOME/.config}/systemd/user
name=x2-opencl-compat
if [[ ${1:-} == --remove ]]; then
    systemctl --user disable --now "$name.timer"
    rm -f "$units/$name.service" "$units/$name.timer"
    systemctl --user daemon-reload
    exit 0
fi
mkdir -p "$units"
cat >"$units/$name.service" <<UNIT
[Unit]
Description=Check upstream llama.cpp against X2 Rusticl
[Service]
Type=oneshot
WorkingDirectory=$PWD
ExecStart=/usr/bin/bash ./upstream-check.sh --changed-only
MemoryMax=8G
MemorySwapMax=0
Nice=10
TimeoutStartSec=20min
UNIT
cat >"$units/$name.timer" <<'UNIT'
[Unit]
Description=Daily X2 OpenCL compatibility test
[Timer]
OnCalendar=*-*-* 09:00:00
Persistent=true
RandomizedDelaySec=5m
[Install]
WantedBy=timers.target
UNIT
systemctl --user daemon-reload
systemctl --user enable --now "$name.timer"
systemctl --user list-timers "$name.timer"
