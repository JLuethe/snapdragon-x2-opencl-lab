#!/usr/bin/env bash
set -eu
cd "$(dirname "$0")"
source ./cascade-model.sh
models=("$@")
if (( ! $# )); then
    cascade_model
    models=("$HOME/local-ai/qwen4-cpu/models/UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" "$model")
fi
for model in "${models[@]}"; do
    test -r "$model"
    if [[ ${LAB_PREFLIGHT:-0} == 1 ]]; then printf "%s\n" "$model"; continue; fi
    awk '/MemAvailable/ {exit ($2 < 28*1024*1024)}' /proc/meminfo
    taskset -c 6-17 .lab/build/bin/llama-bench -dev none -ngl 0 -nopo 1 -t 12 \
        -p 512 -n 128 -r 3 -m "$model" -o json > ".lab/$(basename "$model").json"
done
