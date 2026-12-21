#!/usr/bin/env bash
# Limit both diagnostic tracing and normal inference to 64 IDs.
set -euo pipefail
test "$(wc -w <"$2")" = 64
lib="$PWD/.lab/host/bin"
module="$PWD/.lab/vk35275/d5e0eb68afd59d5b1270378611f51b24e396de95/build/bin/libggml-vulkan.so"
test -f "$module"
d=.lab/vk-precision
mkdir -p "$d"
if [[ $1 == build ]];then
    python3 vk-control.py
    bash probe-guard.sh taskset -c 0 c++ -std=c++17 -O2 -I. -I.lab/stock/include -I.lab/stock/ggml/include "$d/control.cpp" \
        -L"$lib" -Wl,-rpath,"$lib" -lllama -lggml -lggml-base -o "$d/control"
    exit
fi
opts=()
case "$1" in
    trace) opts=(LAB_OP_TRACE=1);;
    trace32) opts=(LAB_OP_TRACE=1 GGML_VK_DISABLE_F16=1);;
    fp-*) layers=${1##*-}; [[ $layers =~ ^(0|1|2|4|8|16)$ ]] || exit 2
        opts=(X2_FP32_LAYERS="$layers");;
    *) exit 2;;
esac
test ! -e "$d/$1.err"
limit=(uclampset -m 0 -M 480)
if [[ $1 == fp-first-16 ]];then limit=();fi
bash probe-guard.sh "${limit[@]}" env -u GGML_VK_DISABLE_F16 -u LAB_OP_TRACE -u X2_FP32_LAYERS "${opts[@]}" GGML_BACKEND_PATH="$module" \
    LAB_SHORT_CONTROL=1 "$d/control" "$M" Vulkan0 "$2" >"$d/$1.csv" 2>"$d/$1.err" || { tail -5 "$d/$1.err"; exit 1; }
tail -1 "$d/$1.err"
tail -1 "$d/$1.csv"
