#!/usr/bin/env bash
# Match the CPU library, memory policy and greedy prompt across the two expert tests.
set -euo pipefail
cd "$(dirname "$0")"
ulimit -c 0
source ./cascade-model.sh
label=${1:-}
out=.lab/layout
mkdir -p "$out"
case ${1:?choose qwen, cascade or vl} in
    qwen) model="$HOME/local-ai/qwen4-cpu/models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
          target='blk[.]39[.]ffn_(gate|up|down)_exps[.]weight=OpenCL' ;;
    cascade) cascade_model
             target='blk[.]51[.]ffn_up_exps[.]weight=OpenCL' ;;
    vl) model="$HOME/A16-Ideogram-4.6-dev-snapdragon/models/text_encoders/Qwen3-VL-8B-Instruct-Q4_K_M.gguf" ;;
    *) exit 2 ;;
esac
test -r "$model"
if [[ ${LAB_PREFLIGHT:-0} == 1 ]]; then exit 0; fi
gpu=fast
if [[ $1 == vl ]]; then gpu=q4idle; fi
for mode in cpu "$gpu"; do
    if [[ $mode == cpu && ${LAB_REUSE_CPU:-0} == 1 ]]; then continue; fi
    args=(-dev none -ngl 0)
    if [[ $mode != cpu ]]; then
        if [[ $1 == vl ]]; then args=(-dev GPUOpenCL -ngl 4)
        else args=(-dev GPUOpenCL -ngl 0 -ot "$target"); fi
    fi
    prefix="$out/$label-$mode"
    run_model() {
        awk '/MemAvailable/ {exit ($2 < 32*1024*1024)}' /proc/meminfo
        systemd-run --user --scope -q -p MemoryMax=29G -p MemoryHigh=27G -p MemorySwapMax=0 \
            timeout 360 taskset -c 6-17 env GGML_SCHED_DEBUG=2 GGML_OPENCL_OPFILTER="ROPE|FLASH_ATTN_EXT" LD_PRELOAD="$PWD/.lab/ops-cpu/bin/libggml-cpu.so.1" \
            ./stock-run "$mode" "$1" -m "$model" -t 12 -lm mmap "${args[@]}" "${@:2}"
    }
    run_model llama-completion --no-repack --no-kv-offload --no-op-offload --no-warmup --no-conversation --no-display-prompt \
        --temp 0 --seed 1 -c 512 -n 32 -fa on -v -p "The capital of France is" \
        >"$prefix.txt" 2>"$prefix.check.log"
    test -s "$prefix.txt"
    run_model llama-bench --repack 0 -nkvo 1 -nopo 1 -p 128 -n 16 -r 2 -fa 1 -o json -v \
        >"$prefix.json" 2>"$prefix.log"
    if [[ $mode != cpu ]]; then
        for suffix in check.log log; do
            if [[ $1 == vl ]]; then grep -m1 'offloaded 4/' "$prefix.$suffix"
            else grep -m1 -E 'node .*MUL_MAT_ID\):.*\[OpenC' "$prefix.$suffix"; fi
        done
        cmp "$out/$label-cpu.txt" "$prefix.txt" || { [[ $? == 1 ]] && exit 3; exit 2; }
    fi
done
