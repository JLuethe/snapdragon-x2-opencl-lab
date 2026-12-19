#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
ulimit -c 0
bin="$PWD/.lab/host/bin"
c++ -std=c++17 -O2 -I.lab/stock/include -I.lab/stock/ggml/include handoff.cpp -L"$bin" -Wl,-rpath,"$bin" -lllama -lggml -lggml-base -o .lab/handoff
systemd-run --user --scope -q -p MemoryMax=10G -p MemorySwapMax=0 timeout 240 ./rusticl env \
    GGML_BACKEND_PATH="$PWD/.lab/x2-module/bin/libggml-opencl.so" GGML_OPENCL_KERNEL_CACHE_DIR=/tmp/cache-x2 \
    taskset -c 6-17 .lab/handoff "${1:-$HOME/local-ai/qwen4-cpu/accel-research/downloads/small.gguf}"
