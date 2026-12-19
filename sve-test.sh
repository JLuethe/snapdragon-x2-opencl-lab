#!/usr/bin/env bash
# One host, changing only ops.cpp, reversing order on the second pass.
set -euo pipefail
cd "$(dirname "$0")"
ulimit -c 0
model=$(realpath "$1")
for test in ops pr33924 pr21958; do
    lib="$PWD/.lab/$test-cpu/bin/libggml-cpu.so.1"
    test -f "$lib"
    LD_PRELOAD="$lib" ldd .lab/host/bin/llama-bench | grep -F "$lib"
done
for trial in 1 2; do
    modes=(ops pr33924 pr21958)
    if [[ $trial == 2 ]]; then modes=(pr21958 pr33924 ops); fi
    for v in "${modes[@]}"; do
        echo "pass $trial $v"
        out=".lab/compare-$v-$trial"
        ./cpu-ab.sh "$v" "$model" -p 4096,8192 -r 1 >"$out.json" 2>"$out.log"
        python3 collect.py "$out.json"
    done
done
rc=0
for v in pr33924 pr21958; do
    echo "checking $v"
    lib="$PWD/.lab/$v-cpu/bin/libggml-cpu.so.1"
    systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 timeout 360 taskset -c 6-17 \
        env LD_PRELOAD="$lib" .lab/host/bin/test-backend-ops test -b CPU -o FLASH_ATTN_EXT \
        -p 'type_K=f16,' --output csv >".lab/fa-$v.csv" 2>".lab/fa-$v.log" || rc=1
done
exit "$rc"
