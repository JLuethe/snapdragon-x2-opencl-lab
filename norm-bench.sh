#!/usr/bin/env bash
# Paired pp2048 controls with identical CPU module, affinity and attention placement.
set -euo pipefail
cd "$(dirname "$0")"
ulimit -c 0
model=$(realpath "${1:?provide the Llama 3.2 1B Q4_0 model}")
mkdir -p .lab/norm
bench_dir=.lab/norm
source ./pp2048.sh
for t in 12 18; do
    bench cpu 0 "$t" start
    bench q4pack 2 "$t" start
    bench q4pack 2 "$t" end
    bench cpu 0 "$t" end
done
bench q4norm 4 12 start
bench q4pack 4 12 start
