#!/usr/bin/env bash
# Follow up on a six-thread standard SwiGLU token mismatch in the document case.
set -euo pipefail
cd "$(dirname "$0")"
model=$(realpath "${1:?Llama 3.2 1B Q4_0 GGUF required}")
mkdir -p .lab/offload
unset LAB_API8K LAB_EXTENDED LAB_SUITE LAB_OP_TRACE LAB_BLOCKS LAB_REPLAY
export LAB_SIX_THREADS=1 LAB_ROUTE=gate LAB_CPU_NORM_ATTN=1 LAB_STATIC_SPLIT=1
export LAB_TRACE_LAYERS=4 LAB_COUNT=1 LAB_GENERATE=1 LAB_FULL_BATCH=1
for mode in q4fast q4gate; do
    prefix=.lab/offload/$mode-six
    rc=0
    ./trace-handoff.sh "$model" "$mode" .lab/document-2048.txt >"$prefix.csv" 2>"$prefix.log" || rc=$?
    echo "$mode exit=$rc"
    if (( rc > 1 )) || [[ $(wc -l <"$prefix.csv") != 18 ]]; then exit 2; fi
done
