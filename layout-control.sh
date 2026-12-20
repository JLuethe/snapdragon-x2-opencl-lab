#!/usr/bin/env bash
# Matched CPU / original / idle-aware / original / CPU pass.
set -euo pipefail
cd "$(dirname "$0")"
model=$(realpath "${1:?provide the 1B model}")
bench_dir=.lab/layout
mkdir -p "$bench_dir"
source ./pp2048.sh
bench cpu 0 12 before
bench q4exact 4 12 before
bench q4idle 4 12 middle
bench q4exact 4 12 after
bench cpu 0 12 after
