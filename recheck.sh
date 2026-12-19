#!/usr/bin/env bash
# Repeat the selected Hexagon path and the CPU-only document test.
set -eu
cd "$(dirname "$0")"
model=$(realpath "$1")
GGML_HEXAGON_MM_SELECT=2 GGML_HEXAGON_FA_SELECT=0 ./htp-logits.sh "$model" >.lab/htp20.csv 2>.lab/htp20.log
systemd-run --user --scope -q -p MemoryMax=8G -p MemorySwapMax=0 timeout 200 \
    taskset -c 6-17 env LD_PRELOAD="$PWD/.lab/ops-cpu/bin/libggml-cpu.so.1" STUDY_SKIP=5 \
    python3 study.py "$model" cpu >.lab/document.jsonl 2>.lab/document.log
