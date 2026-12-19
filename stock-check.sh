#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
model=$(realpath "${1:-$HOME/local-ai/qwen4-cpu/accel-research/downloads/small.gguf}")
[[ -r $model ]] || exit 1
cd "$(dirname "$0")"
out=$(mktemp -d .lab/check-XXXXXX)
echo "Logs in $out"
git -C .lab/stock rev-parse HEAD > "$out/revision"
sha256sum .lab/host/bin/{llama-bench,llama-completion} .lab/*-module/bin/libggml-opencl.so > "$out/hashes"
args=(-v -m "$model" -t 12 -c 512 -n 24 -fa "${FA:-auto}" --no-conversation --no-display-prompt
      --temp 0 --seed 1 --no-warmup -p "The capital of France is")
run() { timeout 120 taskset -c 6-17 ./stock-run "$@"; }
run cpu llama-completion "${args[@]}" -ngl 0 -dev none >"$out/cpu.txt" 2>"$out/cpu.log"
grep -q Paris "$out/cpu.txt"
modes=(upstream "${LAB_MODULE:-x2}")
if [[ ${STOCK_ONLY:-0} == 1 ]]; then modes=(upstream); fi
for mode in "${modes[@]}"; do
    run "$mode" llama-bench --list-devices >"$out/$mode.devices" 2>&1
    grep -F "loaded OpenCL backend from $PWD/.lab/$mode-module/" "$out/$mode.devices" >/dev/null
    if ! grep -q 'GPUOpenCL: Adreno (TM) X2-90' "$out/$mode.devices"; then
        echo "$mode did not register X2-90"
        [[ $mode == upstream && ${STOCK_ONLY:-0} != 1 ]] && grep -q 'drop unsupported device' "$out/$mode.devices" && continue
        exit 1
    fi
    run "$mode" llama-completion "${args[@]}" -dev GPUOpenCL -ngl 99 >"$out/$mode.txt" 2>"$out/$mode.log"
    grep -Fq "using device GPUOpenCL (Adreno (TM) X2-90)" "$out/$mode.log"
    grep -E "OpenCL model buffer size = +[1-9]" "$out/$mode.log"
    grep -E 'offloaded ([1-9][0-9]*)/\1 layers to GPU' "$out/$mode.log"
    diff -u "$out/cpu.txt" "$out/$mode.txt"
    echo "$mode matches CPU"
done
