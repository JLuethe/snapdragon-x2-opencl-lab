#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ulimit -c 0
bin="$PWD/.lab/host/bin"
c++ -std=c++17 -O2 -I.lab/stock/include -I.lab/stock/ggml/include handoff.cpp -L"$bin" -Wl,-rpath,"$bin" -lllama -lggml -lggml-base -o .lab/q4-check
# Reuse the same IDs produced by htp-logits.sh.
test -s .lab/ids.txt
for v in guard tile48; do
    rc=0
    systemd-run --user --scope -q -p MemoryMax=10G -p MemorySwapMax=0 timeout 180 ./rusticl env -u LAB_RUSTICL \
        LAB_DIAGNOSTIC=1 LD_PRELOAD="$PWD/.lab/ops-cpu/bin/libggml-cpu.so.1" \
        GGML_BACKEND_PATH="$PWD/.lab/$v-module/bin/libggml-opencl.so" GGML_OPENCL_KERNEL_CACHE_DIR="/tmp/cache-$v" \
        taskset -c 6-17 .lab/q4-check "$1" GPUOpenCL .lab/ids.txt >".lab/precision-$v.csv" 2>".lab/precision-$v.log" || rc=$?
    [[ $rc -le 1 && $(wc -l <".lab/precision-$v.csv") == 5 ]]
    echo "$v gate=$rc"
done
