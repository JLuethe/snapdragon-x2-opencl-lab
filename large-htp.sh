#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ulimit -c 0
case ${1:-} in
    qwen) model="$HOME/local-ai/qwen4-cpu/models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf";;
    cascade) model="$HOME/local-ai/nemotron-cascade-3-snapdragon/models/cascade-3-Q4_K_M.gguf";;
    *) exit 2;;
esac
test -r "$model"
awk '/MemAvailable/ {exit ($2 < 32*1024*1024)}' /proc/meminfo
layers=${2:-1}
case $layers in
    1) prefix=".lab/large-htp-$1";;
    2|3) prefix=".lab/large-htp-$1-$layers";;
    *) exit 2;;
esac
systemd-run --user --scope -q -p MemoryMax=29G -p MemoryHigh=27G -p MemorySwapMax=0 timeout 180 \
    env GGML_SCHED_DEBUG=2 taskset -c 6-17 ./hexagon-run -m "$model" -t 12 -dev HTP0 -ngl "$layers" \
    -lm mmap --repack 0 -p 32 -n 0 -r 1 -fa 1 -v -o json >"$prefix.json" 2>"$prefix.log"
grep -m1 -E "offloaded $layers/" "$prefix.log"
grep -m1 -E 'node .*MUL_MAT\):.*\[ *HTP' "$prefix.log"
