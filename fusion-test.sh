#!/usr/bin/env bash
set -euo pipefail
d=.lab/fanout-module/bin
lib="$PWD/.lab/host/bin"
test "$(wc -w <"$2")" = 64
if [[ $1 == build ]];then
    sed 's/dev ? 99 : 0/dev ? 15 : 0/;s/c.offload_kqv = c.op_offload = dev != nullptr;/c.offload_kqv = c.op_offload = false;/' handoff.cpp >"$d/control.cpp"
    bash probe-guard.sh taskset -c 0 c++ -std=c++17 -O2 -I. -I.lab/stock/include -I.lab/stock/ggml/include "$d/control.cpp" \
        -L"$lib" -Wl,-rpath,"$lib" -lllama -lggml -lggml-base -o "$d/control"
    exit
fi
opts=()
case "$1" in
    *-on) opts=(X2_FUSE_PACK=1);;
    *-off) ;;
    *) exit 2;;
esac
test ! -e "$d/$1.err"
bash probe-guard.sh ./rusticl env -u X2_FUSE_PACK "${opts[@]}" GGML_OPENCL_OPFILTER='ROPE|FLASH_ATTN_EXT' \
    GGML_BACKEND_PATH="$PWD/$d/libggml-opencl.so" GGML_OPENCL_KERNEL_CACHE_DIR=/tmp/cache-q4pack \
    LAB_SHORT_CONTROL=1 "$d/control" "$M" GPUOpenCL "$2" >"$d/$1.csv" 2>"$d/$1.err" || { tail -6 "$d/$1.err";exit 1; }
tail -1 "$d/$1.csv"
tail -1 "$d/$1.err"
if [[ $1 == *-on ]];then grep -c '^x2 consumed' "$d/$1.err";fi
