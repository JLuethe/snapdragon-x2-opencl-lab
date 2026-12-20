#!/usr/bin/env bash
# Run from the LAYOUT.md environment with its original CPU references.
set -euo pipefail
cd "$(dirname "$0")"
model=$(realpath "${1:?provide Llama 3.2 1B Q4_0}")
out=.lab/attention
mkdir -p "$out"
unset LAB_CPU_NORM_ATTN GGML_OPENCL_OPFILTER LAB_OLD_ROPE LAB_OLD_FA LAB_NO_SHARE LAB_FA_TEST
unset LAB_SUITE LAB_EXTENDED LAB_ALL_CORES LAB_SIX_THREADS LAB_API8K LAB_OP_TRACE LAB_REPLAY
unset LAB_BLOCKS LAB_ISOLATE_KV LAB_COUNT LAB_GENERATE LAB_EVENTS LAB_FULL_BATCH
export LAB_TIMEOUT=1600
for mode in q4attn q4share q4stream; do
    ./variant-build.sh "$mode" >"$out/$mode-build.log" 2>&1
done
LAB_OLD_FA=1 ./attention-replay.sh "$model" rope
# Hold OpenCL scalar exp fixed for these arithmetic comparisons.
LAB_FA_TEST=5 ./attention-replay.sh "$model" first
for i in 1 2 3 4; do
    LAB_FA_TEST=$i ./attention-replay.sh "$model" "test$i"
done
./attention-replay.sh "$model" precise
./attention-replay.sh "$model" stream q4stream
./tile-sweep.sh nibbles >"$out/nibbles.csv"
export LAB_COUNT=1 LAB_GENERATE=1 LAB_EVENTS=1 LAB_ROUTE=gpu
for mode in q4attn q4share q4stream; do
    ./accuracy-check.sh "$model" "$mode" 17
done
LAB_API8K=1 LAB_STATIC_SPLIT=1 LAB_TRACE_LAYERS=17 LAB_FULL_BATCH=1 \
    ./trace-handoff.sh "$model" q4stream >"$out/long.csv" 2>"$out/long.log"
python3 attention_results.py
