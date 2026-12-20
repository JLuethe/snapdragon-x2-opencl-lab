#!/usr/bin/env bash
# Requires the normalization study environment and prompt sets. Run serially.
set -euo pipefail
cd "$(dirname "$0")"
model=$(realpath "${1:?provide Llama 3.2 1B Q4_0}")
mkdir -p .lab/gemm
unset LAB_ALL_CORES LAB_SIX_THREADS LAB_API8K LAB_EXTENDED LAB_SUITE LAB_REPLAY LAB_OP_TRACE
unset LAB_COUNT LAB_EVENTS LAB_GENERATE LAB_BLOCKS LAB_ISOLATE_KV
export LAB_CPU_NORM_ATTN=1 LAB_ROUTE=gate-norm LAB_TIMEOUT=1400
for mode in q4reuse q4gemv q4tile q4vec q4exact; do
    ./variant-build.sh "$mode" >".lab/gemm/$mode-build.log" 2>&1
done
LAB_TILE=1 ./check-q4-cpu.sh >.lab/gemm/direct.csv
LAB_AFFINE=1 ./check-q4-cpu.sh >.lab/gemm/affine.csv
./tile-sweep.sh >.lab/gemm/sweep.csv
./tile-sweep.sh wide >.lab/gemm/wide.csv
./tile-sweep.sh 32 32 2 4 0 1 >.lab/gemm/paired.csv
for mode in q4pack q4reuse; do
    LAB_COUNT=1 LAB_EVENTS=1 LAB_TRACE_LAYERS=4 LAB_FULL_BATCH=1 LAB_STATIC_SPLIT=1 \
        ./trace-handoff.sh "$model" "$mode" .lab/document-2048.txt \
        >".lab/gemm/$mode.csv" 2>".lab/gemm/$mode.log"
done
for mode in q4gemv q4tile q4vec q4exact; do
    layers=15
    case "$mode" in
        q4gemv) name=replay ;;
        q4tile) name=tile-replay ;;
        q4vec) name=vec-replay ;;
        q4exact) name=exact-replay; layers=17 ;;
    esac
    LAB_SIX_THREADS=1 LAB_OP_TRACE=1 LAB_REPLAY=1 LAB_TRACE_LAYERS="$layers" LAB_STATIC_SPLIT=1 \
        ./trace-handoff.sh "$model" "$mode" .lab/document-2048.txt \
        >".lab/gemm/$name.csv" 2>".lab/gemm/$name.log"
done
./gemm-bench.sh "$model"
./gemm-bench.sh "$model" vector
export LAB_COUNT=1 LAB_GENERATE=1
./accuracy-check.sh "$model" q4reuse 4
LAB_EVENTS=1 ./accuracy-check.sh "$model" q4gemv 15
for n in 3 4 15; do
    LAB_EVENTS=1 ./accuracy-check.sh "$model" q4tile "$n"
done
LAB_EXTENDED=1 ./accuracy-check.sh "$model" q4tile 15
# Preserve the known failing control. Incomplete runs must still stop the study.
LAB_EVENTS=1 ./accuracy-check.sh "$model" q4vec 17 || [[ $? == 1 ]]
LAB_EVENTS=1 ./accuracy-check.sh "$model" q4vec 4
LAB_EVENTS=1 ./accuracy-check.sh "$model" q4exact 17
bench_dir=.lab/gemm
source ./pp2048.sh
bench q4exact 17 12 start
LAB_EXTENDED=1 ./accuracy-check.sh "$model" q4exact 17
python3 gemm-results.py .lab/gemm/export
