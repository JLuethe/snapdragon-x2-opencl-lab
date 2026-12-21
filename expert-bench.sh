#!/usr/bin/env bash
# Limit model residency. Compare the same prompt and thread configuration with one expert layer on GPU.
set -euo pipefail
cd "$(dirname "$0")"
ulimit -c 0
source ./cascade-model.sh
label=${1:-}
case $1 in
    qwen) model="$HOME/local-ai/qwen4-cpu/models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
          target='blk[.]39[.]ffn_(gate|up|down)_exps[.]weight=OpenCL';;
    cascade) cascade_model
          target='blk[.]51[.]ffn_up_exps[.]weight=OpenCL';;
    *) exit 2;;
esac
case $2 in
    cpu) args=(-dev none -ngl 0);;
    lab|fast) args=(-dev GPUOpenCL -ngl 0 -ot "$target");;
    *) exit 2;;
esac
pp=${LAB_EXPERT_PP:-64}
[[ $pp =~ ^(64|128|256|512)$ ]] || exit 2
out=".lab/expert-$label-$2"
if [[ $pp != 64 ]]; then out="$out-pp$pp"; fi
test -r "$model"
if [[ ${LAB_PREFLIGHT:-0} == 1 ]]; then exit 0; fi
awk '/MemAvailable/ {exit ($2 < 32*1024*1024)}' /proc/meminfo
run_expert() {
    systemd-run --user --scope -q -p MemoryMax=29G -p MemoryHigh=27G -p MemorySwapMax=0 timeout 240 \
        env GGML_SCHED_DEBUG=2 taskset -c 6-17 ./stock-run "$2" "$1" -m "$model" -t 12 \
        "${args[@]}" "${@:3}"
}
if [[ ${3:-bench} == check ]]; then
    [[ $pp == 64 ]] || exit 2
    if [[ $2 == cpu ]]; then args+=(--no-op-offload); fi
    run_expert llama-completion "$2" --no-repack -lm mmap --no-warmup --no-conversation --no-display-prompt \
        --temp 0 --seed 1 -c 512 -n 12 -fa on -v -p "The capital of France is" \
        >"$out.txt" 2>"$out.check.log"
    test -s "$out.txt"
    if [[ $2 != cpu ]]; then
        grep -m1 -E 'node .*MUL_MAT_ID\):.*\[OpenC' "$out.check.log"
        diff -u ".lab/expert-$label-cpu.txt" "$out.txt"
    fi
    exit 0
fi
if [[ $2 == cpu ]]; then args+=(-nopo 1); fi
run_expert llama-bench "$2" --repack 0 -lm mmap -p "$pp" -n 16 -r 2 -fa 1 -o json -v >"$out.json" 2>"$out.log"
if [[ $2 != cpu ]]; then
    grep -m1 -E 'node .*MUL_MAT_ID\):.*\[OpenC' "$out.log"
fi
python3 collect.py "$out.json"
