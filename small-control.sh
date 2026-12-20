#!/usr/bin/env bash
# Fixed-size CPU and OpenCL handoff comparison. Run inside the lab guard.
set -eu
ulimit -c 0
cd "$(dirname "$0")"
model=$(realpath "${1:?Llama 1B GGUF}")
ids=$(realpath "${2:?64 Llama token IDs}")
test "$(stat -c %s "$model")" = 773025920
test "$(wc -w <"$ids")" = 64
lib="$PWD/.lab/host/bin"
module="$PWD/.lab/opencl-a1b437e1217a3452d2dcfd073f135da3ca791fa6/portable-build/bin/libggml-opencl.so"
test -f "$module"
tmp=$(mktemp -d .lab/short-XXXXXX)
trap 'rm -f "$tmp/control"; rmdir "$tmp"' EXIT
c++ -std=c++17 -O2 -I.lab/stock/include -I.lab/stock/ggml/include handoff.cpp \
    -L"$lib" -Wl,-rpath,"$lib" -lllama -lggml -lggml-base -o "$tmp/control"
./rusticl env -u LAB_TRACE_HANDOFF -u LAB_OP_TRACE -u LAB_LONG -u GGML_OPENCL_OPFILTER \
    GGML_BACKEND_PATH="$module" GGML_OPENCL_KERNEL_CACHE_DIR=/tmp/merged-portable \
    LAB_SHORT_CONTROL=1 "$tmp/control" "$model" GPUOpenCL "$ids"
