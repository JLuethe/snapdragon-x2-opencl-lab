#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ulimit -c 0
model=$(realpath "${1:?provide the 1B Q4_0 model}")
mode=${2:?select htp or an OpenCL test module}
tmp=$(mktemp -d .lab/trace-XXXXXX)
trap 'rm -rf "$tmp"' EXIT
opts=()
if [[ -n ${LAB_CPU_NORM_ATTN:-} ]]; then
    export GGML_OPENCL_OPFILTER="RMS_NORM|ROPE|FLASH_ATTN_EXT|SWIGLU|SILU|GLU"
fi
case "$mode" in
htp)
    root=${ACCEL_ROOT:-$HOME/local-ai/qwen4-cpu/accel-research}
    pkg="$root/linux-arm64-snapdragon/llama-b12973"
    includes=(-I"$pkg/include")
    lib="$pkg/lib"
    dev=HTP0
    head -1 "${3:-.lab/long-ids.txt}" >"$tmp/ids"
    opts=(env LAB_LONG=1 GGML_HEXAGON_MM_SELECT=2 GGML_HEXAGON_FA_SELECT=0
        LD_LIBRARY_PATH="$lib:$root/fastrpc-src/src/.libs" ADSP_LIBRARY_PATH="$lib" LAB_BACKEND_DIR="$lib")
    ;;
guard|tile128|q4cpu|q8match|q8both|q8sum|half-a|half-b|tile48)
    includes=(-I.lab/stock/include -I.lab/stock/ggml/include)
    lib="$PWD/.lab/host/bin"
    dev=GPUOpenCL
    if [[ -n ${LAB_EXTENDED:-} ]]; then
        for n in 2048 4096 8192; do cat .lab/{api,bench,graph}-$n.txt; done >"$tmp/ids"
    elif [[ -n ${LAB_SUITE:-} ]]; then
        cat .lab/{document,code,reason}-2048.txt >"$tmp/ids"
    else
        tail -1 "${3:-.lab/ids.txt}" >"$tmp/ids"
    fi
    opts=(./rusticl env -u LAB_RUSTICL -u LAB_LONG -u LAB_BACKEND_DIR
        LD_PRELOAD="$PWD/.lab/ops-cpu/bin/libggml-cpu.so.1"
        GGML_BACKEND_PATH="$PWD/.lab/$mode-module/bin/libggml-opencl.so" GGML_OPENCL_KERNEL_CACHE_DIR="/tmp/cache-$mode")
    ;;
*) exit 2 ;;
esac
c++ -std=c++17 -O2 "${includes[@]}" handoff.cpp -L"$lib" -Wl,-rpath,"$lib" -lllama -lggml -lggml-base -o "$tmp/trace"
systemd-run --user --scope -q -p MemoryMax=14G -p MemorySwapMax=0 timeout 420 "${opts[@]}" \
    LAB_TRACE_HANDOFF=1 taskset -c 6-17 "$tmp/trace" "$model" "$dev" "$tmp/ids"
