#!/usr/bin/env bash
# Run after gemm-study.sh and the fast expert module build. Use a fresh shell.
set -euo pipefail
cd "$(dirname "$0")"
model=$(realpath "${1:?provide Llama 3.2 1B Q4_0}")
mkdir -p .lab/layout
unset GGML_OPENCL_OPFILTER LAB_CPU_NORM_ATTN LAB_EXTENDED LAB_API8K LAB_ALL_CORES LAB_SIX_THREADS
unset LAB_SUITE LAB_TRACE_LAYERS LAB_REPLAY LAB_OP_TRACE LAB_BLOCKS LAB_ISOLATE_KV LAB_REUSE_CPU
unset LAB_COUNT LAB_EVENTS LAB_GENERATE LAB_FULL_BATCH LAB_STATIC_SPLIT
export LAB_TIMEOUT=1400
for mode in q4idle q4layout q4mixed; do
    ./variant-build.sh "$mode" >".lab/layout/$mode-build.log" 2>&1
done
./dot-probe.sh
LAB_MIXED=1 ./check-q4-cpu.sh >.lab/layout/direct.csv
LAB_OP_TRACE=1 LAB_REPLAY=1 LAB_TRACE_LAYERS=17 LAB_STATIC_SPLIT=1 \
    ./trace-handoff.sh "$model" q4exact .lab/document-2048.txt \
    >.lab/layout/gpu-replay.csv 2>.lab/layout/gpu-replay.log
(
    export LAB_COUNT=1 LAB_GENERATE=1 LAB_EVENTS=1
    # Keep complete negative results. Missing rows are a hard failure.
    LAB_ROUTE=gpu ./accuracy-check.sh "$model" q4exact 17 || [[ $? == 1 ]]
    GGML_OPENCL_OPFILTER=ROPE LAB_ROUTE=gpu-fa ./accuracy-check.sh "$model" q4exact 17 || [[ $? == 1 ]]
    export LAB_CPU_NORM_ATTN=1
    LAB_ROUTE=gpu-rope ./accuracy-check.sh "$model" q4exact 17 || [[ $? == 1 ]]
    for mode in q4exact q4idle q4layout q4mixed; do
        LAB_ROUTE=gate-norm ./accuracy-check.sh "$model" "$mode" 17
    done
)
./layout-bench.sh "$model"
LAB_API8K=1 LAB_ROUTE=gate-norm LAB_CPU_NORM_ATTN=1 LAB_STATIC_SPLIT=1 LAB_TRACE_LAYERS=17 \
    LAB_COUNT=1 LAB_GENERATE=1 LAB_FULL_BATCH=1 ./trace-handoff.sh "$model" q4idle \
    >.lab/layout/confirm.csv 2>.lab/layout/confirm.log
./layout-control.sh "$model"
LAB_API8K=1 LAB_ROUTE=gate-norm LAB_CPU_NORM_ATTN=1 LAB_STATIC_SPLIT=1 LAB_TRACE_LAYERS=17 \
    LAB_COUNT=1 LAB_GENERATE=1 LAB_FULL_BATCH=1 ./trace-handoff.sh "$model" q4mixed \
    >.lab/layout/mixed8k.csv 2>.lab/layout/mixed8k.log
for name in vl cascade qwen; do
    ./layout-models.sh "$name" || [[ $? == 3 ]]
done
python3 layout_results.py
