#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
ulimit -c 0
model=${1:-$HOME/local-ai/qwen4-cpu/accel-research/downloads/small.gguf}
args=(-m "$model" -n "${TOKENS:-24}" "The capital of France is")
bin=.lab/build/bin/llama-simple
taskset -c 6-17 "$bin" -ngl 0 "${args[@]}" > .lab/ref.txt 2>.lab/ref.log
timeout 120 ./rusticl taskset -c 6-17 "$bin" -ngl "${LAYERS:-99}" "${args[@]}" > .lab/test.txt 2>.lab/test.log
grep -E 'offloaded [1-9][0-9]*/' .lab/test.log
diff -u .lab/ref.txt .lab/test.txt
