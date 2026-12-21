#!/usr/bin/env bash
# Trace routing on resident models. These are cold placement checks, not speed comparisons.
set -euo pipefail
cd "$(dirname "$0")"
ulimit -c 0
source ./cascade-model.sh
label=${1:-}
case "${1:-}" in
    qwen) model="$HOME/local-ai/qwen4-cpu/models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf";;
    cascade) cascade_model;;
    inkling) model="$HOME/Code/s16-inkling-2-mini-base/Inkling-2-Mini-Base-Q4_K_M.gguf";;
    *) echo 'Expected qwen, cascade or inkling' >&2; exit 2;;
esac
test -r "$model"
if [[ ${LAB_PREFLIGHT:-0} == 1 ]]; then exit 0; fi
awk '/MemAvailable/ {exit ($2 < 32*1024*1024)}' /proc/meminfo
out=".lab/placement-$label"
systemd-run --user --scope -q -p MemoryMax=29G -p MemoryHigh=27G -p MemorySwapMax=0 \
    timeout 150 env GGML_SCHED_DEBUG=2 taskset -c 6-17 ./stock-run x2 llama-bench \
    -m "$model" -t 12 -dev GPUOpenCL -ngl 1 -ncmoe 100 --repack 0 -lm mmap \
    -p 16 -n 0 -r 1 -fa 1 -o json -v >"$out.json" 2>"$out.log"
grep -E 'offloaded 1/|OpenCL model buffer' "$out.log"
