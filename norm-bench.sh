#!/usr/bin/env bash
# Paired pp2048 controls with identical CPU module, affinity and attention placement.
set -euo pipefail
cd "$(dirname "$0")"
ulimit -c 0
model=$(realpath "${1:?provide the Llama 3.2 1B Q4_0 model}")
mkdir -p .lab/norm
bench() {
    local mode=$1 layers=$2 threads=$3 tag=$4 cores=6-17 device=GPUOpenCL
    local out=.lab/norm/$tag-$mode-$layers-$threads
    if [[ $mode == cpu ]]; then device=none; fi
    if [[ $threads == 18 ]]; then cores=0-17; fi
    systemd-run --user --scope -q -p MemoryMax=14G -p MemorySwapMax=0 timeout 420 \
        taskset -c "$cores" env LD_PRELOAD="$PWD/.lab/ops-cpu/bin/libggml-cpu.so.1" \
        GGML_OPENCL_OPFILTER='ROPE|FLASH_ATTN_EXT' \
        ./stock-run "$mode" llama-bench -v -m "$model" -o json -t "$threads" -dev "$device" \
        -ngl "$layers" -nopo 1 -nkvo 1 -b 2048 -ub 2048 -fa 1 -p 2048 -n 0 -r 3 \
        >"$out.json" 2>"$out.log"
    if [[ $mode != cpu ]]; then grep -q "offloaded $layers/17 layers" "$out.log"; fi
    python3 -c 'import json,sys; print(sys.argv[1],json.load(open(sys.argv[1]))[0]["avg_ts"])' "$out.json"
}
for t in 12 18; do
    bench cpu 0 "$t" start
    bench q4pack 2 "$t" start
    bench q4pack 2 "$t" end
    bench cpu 0 "$t" end
done
bench q4norm 4 12 start
bench q4pack 4 12 start
