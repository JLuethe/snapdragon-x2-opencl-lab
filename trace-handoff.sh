#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
ulimit -c 0
model=$(realpath "${1:?provide the 1B Q4_0 model}")
mode=${2:?select htp or an OpenCL test module}
tmp=$(mktemp -d .lab/trace-XXXXXX)
trap 'rm -rf "$tmp"' EXIT
opts=()
cores=6-17
if [[ -n ${LAB_ALL_CORES:-} ]]; then
    [[ -z ${LAB_SIX_THREADS:-} ]] || exit 2
    cores=0-17
elif [[ -n ${LAB_SIX_THREADS:-} ]]; then
    cores=0-5
else
    unset LAB_SIX_THREADS
fi
if [[ -z ${LAB_ALL_CORES:-} ]]; then unset LAB_ALL_CORES; fi
if [[ -n ${LAB_CPU_NORM_ATTN:-} ]]; then
    case ${LAB_ROUTE:-control} in
        control) export GGML_OPENCL_OPFILTER="RMS_NORM|ROPE|FLASH_ATTN_EXT|SWIGLU|SILU|GLU" ;;
        gate) export GGML_OPENCL_OPFILTER="RMS_NORM|ROPE|FLASH_ATTN_EXT" ;;
        gate-norm) export GGML_OPENCL_OPFILTER="ROPE|FLASH_ATTN_EXT" ;;
        gpu-rope) export GGML_OPENCL_OPFILTER="FLASH_ATTN_EXT" ;;
        *) exit 2 ;;
    esac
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
guard|tile128|q4cpu|q4fast|q4gate|q4norm|q4pack|q4reuse|q4gemv|q4tile|q4vec|q4exact|q4idle|q4layout|q4mixed|q4attn|q4share|q4stream|q8match|q8both|q8sum|half-a|half-b|tile48)
    includes=(-I.lab/stock/include -I.lab/stock/ggml/include)
    lib="$PWD/.lab/host/bin"
    dev=GPUOpenCL
    if [[ -n ${LAB_API8K:-} ]]; then
        cat .lab/api-8192.txt >"$tmp/ids"
    elif [[ -n ${LAB_EXTENDED:-} ]]; then
        for n in 2048 4096 8192; do cat .lab/{api,bench,graph}-$n.txt; done >"$tmp/ids"
    elif [[ -n ${LAB_SUITE:-} ]]; then
        cat .lab/{document,code,reason}-2048.txt >"$tmp/ids"
    else
        tail -1 "${3:-.lab/ids.txt}" >"$tmp/ids"
    fi
    preload="$PWD/.lab/ops-cpu/bin/libggml-cpu.so.1"
    if [[ -n ${LAB_COUNT:-} ]]; then
        c++ -O2 -shared -fPIC -std=c++17 -I.lab/root/usr/include cl-count.cpp -Wl,--no-as-needed -lOpenCL -ldl -o "$tmp/count.so"
        preload="$PWD/$tmp/count.so:$preload"
    fi
    opts=(./rusticl env -u LAB_RUSTICL -u LAB_LONG -u LAB_BACKEND_DIR
        LD_PRELOAD="$preload"
        GGML_BACKEND_PATH="$PWD/.lab/$mode-module/bin/libggml-opencl.so" GGML_OPENCL_KERNEL_CACHE_DIR="/tmp/cache-$mode")
    ;;
*) exit 2 ;;
esac
c++ -std=c++17 -O2 "${includes[@]}" handoff.cpp -L"$lib" -Wl,-rpath,"$lib" -lllama -lggml -lggml-base -o "$tmp/trace"
systemd-run --user --scope -q -p MemoryMax=14G -p MemorySwapMax=0 timeout "${LAB_TIMEOUT:-420}" "${opts[@]}" \
    LAB_TRACE_HANDOFF=1 taskset -c "$cores" "$tmp/trace" "$model" "$dev" "$tmp/ids"
