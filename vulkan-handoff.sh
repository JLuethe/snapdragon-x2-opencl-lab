#!/usr/bin/env bash
# Run within guard.py with the same 64-ID control used by sync-control.sh.
set -euo pipefail
ulimit -c 0
model=$(realpath "$1")
ids=$(realpath "$2")
test "$(stat -c %s "$model")" = 773025920
test "$(wc -w <"$ids")" = 64
lib="$PWD/.lab/host/bin"
module="$PWD/.lab/vk35275/d5e0eb68afd59d5b1270378611f51b24e396de95/build/bin/libggml-vulkan.so"
test -f "$module"
tmp=$(mktemp -d .lab/hybrid-XXXXXX)
c++ -std=c++17 -O2 -I.lab/stock/include -I.lab/stock/ggml/include handoff.cpp \
    -L"$lib" -Wl,-rpath,"$lib" -lllama -lggml -lggml-base -o "$tmp/control"
env -u LAB_TRACE_HANDOFF -u LAB_OP_TRACE -u LAB_LONG GGML_BACKEND_PATH="$module" \
    LAB_SHORT_CONTROL=1 "$tmp/control" "$model" Vulkan0 "$ids"
