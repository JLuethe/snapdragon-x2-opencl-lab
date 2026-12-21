#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
d=.lab/vk-suite
lib=$PWD/.lab/host/bin
module="$PWD/.lab/vk35275/d5e0eb68afd59d5b1270378611f51b24e396de95/build/bin/libggml-vulkan.so"
run(){ bash probe-guard.sh taskset -c 0-1 "$@"; }
case "$1" in
    build) run c++ -std=c++17 -O2 -I.lab/stock/ggml/include vk-projection.cpp -L"$lib" -Wl,-rpath,"$lib" -lggml -lggml-base -lggml-cpu -o "$d/matrix";exit;;
    qwen) args=("$Q4_MODEL" Qwen4 blk.0.ffn_gate_shexp.weight blk.0.ffn_down_shexp.weight);;
    cascade) args=("$V/models/v2b.gguf" Cascade blk.0.ssm_out.weight blk.3.ffn_up_shexp.weight);;
    *) exit 2;;
esac
test ! -e "$d/$1.matrix.err"
run env -u GGML_VK_DISABLE_F16 GGML_BACKEND_PATH="$module" "$d/matrix" "${args[@]}" >"$d/$1.matrix.csv" 2>"$d/$1.matrix.err" || { tail -4 "$d/$1.matrix.err";exit 1; }
test "$(wc -l <"$d/$1.matrix.csv")" -eq 7
tail -1 "$d/$1.matrix.err"
cp "$d/$1.matrix.csv" "results/precision/$1.csv"
cat "$d/$1.matrix.csv"
