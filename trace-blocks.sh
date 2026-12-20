#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mode=${2:-q4cpu}
[[ $mode == q4cpu || $mode == q4fast || $mode == tile128 ]]
mkdir -p .lab/scaling
unset LAB_SUITE LAB_REPLAY LAB_EXTENDED LAB_TRACE_LAYERS LAB_CPU_NORM_ATTN LAB_STATIC_SPLIT GGML_OPENCL_OPFILTER
base=.lab/scaling/$mode
LAB_OP_TRACE=1 LAB_BLOCKS=1 ./trace-handoff.sh "$1" "$mode" .lab/document-2048.txt >"$base.raw" 2>"$base.log"
[[ $(wc -l <"$base.raw") == 840 ]]
split -l 280 -d --additional-suffix=.csv "$base.raw" "$base-"
