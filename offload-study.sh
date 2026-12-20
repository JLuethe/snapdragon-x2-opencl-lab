#!/usr/bin/env bash
# Compare the same 2K histories and independent greedy responses. Run serially.
set -euo pipefail
cd "$(dirname "$0")"
model=$(realpath "${1:?Llama 3.2 1B Q4_0 GGUF required}")
mkdir -p .lab/offload
unset LAB_SIX_THREADS LAB_EXTENDED LAB_API8K LAB_BLOCKS LAB_REPLAY LAB_OP_TRACE
export LAB_GENERATE=1 LAB_COUNT=1 LAB_CPU_NORM_ATTN=1
./integer-sweep.sh 4 4 1 >.lab/offload/paired.csv
trial() {
    local mode=$1 route=$2 rc=0
    LAB_ROUTE="$route" ./accuracy-check.sh "$model" "$mode" 4 >".lab/offload/$mode-$route.txt" || rc=$?
    echo "$mode $route exit=$rc"
    if (( rc > 1 )); then exit "$rc"; fi
    tail -1 ".lab/offload/$mode-$route.txt"
}
trial q4cpu control
trial q4fast control
trial q4fast gate
trial q4gate gate
trial q4gate gate-norm
# One extended confirmation using the normal 12-thread placement.
unset LAB_ROUTE
rc=0
LAB_API8K=1 LAB_ROUTE=gate LAB_STATIC_SPLIT=1 LAB_TRACE_LAYERS=4 LAB_FULL_BATCH=1 \
    ./trace-handoff.sh "$model" q4gate >.lab/offload/confirm.csv 2>.lab/offload/confirm.log || rc=$?
echo "8K confirmation exit=$rc"
if (( rc > 1 )); then exit "$rc"; fi
