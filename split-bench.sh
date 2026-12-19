#!/usr/bin/env bash
# Use the same CPU module and prohibit opportunistic offload in both arms.
set -euo pipefail
ulimit -c 0
cd "$(dirname "$0")"
model=${1:?provide the 1B Q4_0 model}
out=.lab/limited-bench
mkdir -p "$out"
for mode in cpu tile48;do
    args=(-dev none -ngl 0)
    if [[ $mode == tile48 ]]; then args=(-dev GPUOpenCL -ngl 2); fi
    systemd-run --user --scope -q -p MemoryMax=10G -p MemorySwapMax=0 timeout 180 \
        env LD_PRELOAD="$PWD/.lab/ops-cpu/bin/libggml-cpu.so.1" taskset -c 6-17 \
        ./stock-run "$mode" llama-bench -m "$model" -t 12 -p 2048 -n 32 -fa 1 -nopo 1 \
        -r 3 -v -o json "${args[@]}" >"$out/$mode.json" 2>"$out/$mode.log"
done
grep -m1 'offloaded 2/17 layers' "$out/tile48.log"
python3 collect.py "$out"/{cpu,tile48}.json >"$out/samples.csv"
