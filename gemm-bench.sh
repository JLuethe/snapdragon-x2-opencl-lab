#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ulimit -c 0
model=$(realpath "${1:?provide the Llama 3.2 1B Q4_0 model}")
bench_dir=.lab/gemm
mkdir -p "$bench_dir"
source ./pp2048.sh
if [[ ${2:-} == vector ]]; then
    bench q4vec 4 12 start
    bench q4vec 17 12 start
    bench cpu 0 12 confirm
    exit 0
fi
bench cpu 0 12 start
bench q4pack 4 12 start
bench q4reuse 4 12 start
bench q4gemv 4 12 start
bench q4tile 4 12 start
bench q4tile 3 12 start
bench q4tile 15 12 start
bench cpu 0 12 end
