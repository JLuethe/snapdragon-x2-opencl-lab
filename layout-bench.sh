#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
model=$(realpath "${1:?provide the 1B model}")
bench_dir=.lab/layout
mkdir -p "$bench_dir"
source ./pp2048.sh
bench q4idle 4 12 start
bench q4layout 4 12 start
bench q4layout 4 12 end
bench q4idle 4 12 end
bench q4idle 17 12 start
bench q4layout 17 12 start
bench q4mixed 4 12 start
bench q4mixed 17 12 start
bench q4idle 17 12 confirm
bench q4mixed 17 12 end
bench q4idle 17 12 end
bench q4mixed 4 12 end
