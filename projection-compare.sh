#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
unset LAB_ACC32
d=.lab/vk-suite
case "$1" in
    cl) prefix=(./rusticl env LAB_CL=1 GGML_OPENCL_KERNEL_CACHE_DIR=/tmp/cache-q4pack); module="$PWD/.lab/fanout-module/bin/libggml-opencl.so";;
    vk) prefix=(env -u LAB_CL); module="$PWD/.lab/vk35275/d5e0eb68afd59d5b1270378611f51b24e396de95/build/bin/libggml-vulkan.so";;
    fp) prefix=(env -u LAB_CL LAB_ACC32=1); module="$PWD/.lab/vk35275/d5e0eb68afd59d5b1270378611f51b24e396de95/build/bin/libggml-vulkan.so";;
    *) exit 2;;
esac
case "$2" in
    qwen) args=("$Q4_MODEL" Qwen4 blk.0.ffn_gate_shexp.weight blk.0.ffn_down_shexp.weight);;
    cascade) args=("$V/models/v2b.gguf" Cascade blk.0.ssm_out.weight blk.3.ffn_up_shexp.weight);;
    *) exit 2;;
esac
f=$d/median-$1-$2
test ! -e "$f.err"
bash probe-guard.sh taskset -c 0-1 "${prefix[@]}" env -u GGML_VK_DISABLE_F16 GGML_BACKEND_PATH="$module" LAB_TIMED=1 "$d/matrix" "${args[@]}" >"$f.csv" 2>"$f.err" || { tail -5 "$f.err";exit 1; }
test "$(wc -l <"$f.csv")" -eq 7
tail -1 "$f.err"
cp "$f.csv" results/precision/
cat "$f.csv"
